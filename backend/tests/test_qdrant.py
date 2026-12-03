import asyncio
from typing import Any

import pytest
from fastapi.testclient import TestClient
from qdrant_client import AsyncQdrantClient, models

from app.core.config import Settings
from app.main import create_app
from app.rag import Document, QdrantVectorStore, VectorStoreStatus
from app.rag.qdrant import INDEXED_KEYWORD_FIELDS

COLLECTION = "test_collection"
EXPECTED_INDEXES = [
    ("metadata.tiers", models.PayloadSchemaType.KEYWORD),
    ("metadata.category", models.PayloadSchemaType.KEYWORD),
    ("metadata.doc_id", models.PayloadSchemaType.KEYWORD),
]
REFUND_CHUNK = Document(
    id="refund-policy:0",
    content="Refunds are issued within 5 business days.",
    metadata={"doc_id": "refund-policy", "category": "billing", "tiers": ["pro", "business"]},
)


@pytest.fixture
def qdrant() -> AsyncQdrantClient:
    return AsyncQdrantClient(":memory:")


@pytest.fixture
def store(qdrant: AsyncQdrantClient, monkeypatch: pytest.MonkeyPatch) -> QdrantVectorStore:
    store = QdrantVectorStore(qdrant, COLLECTION, "BAAI/bge-small-en-v1.5")
    # A fixed vector: these tests are about payloads, so skip the embedding model.
    monkeypatch.setattr(store, "_embed", lambda _: [1.0] + [0.0] * 383)
    return store


@pytest.fixture
def created_indexes(monkeypatch: pytest.MonkeyPatch) -> list[tuple[str, Any]]:
    """Records index requests, because the in-memory Qdrant doesn't store indexes."""
    created: list[tuple[str, Any]] = []
    original = AsyncQdrantClient.create_payload_index

    async def record(self: AsyncQdrantClient, **kwargs: Any) -> models.UpdateResult:
        created.append((kwargs["field_name"], kwargs["field_schema"]))
        return await original(self, **kwargs)

    monkeypatch.setattr(AsyncQdrantClient, "create_payload_index", record)
    return created


def test_startup_creates_payload_indexes(
    settings: Settings,
    qdrant: AsyncQdrantClient,
    created_indexes: list[tuple[str, Any]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("app.main.build_qdrant_client", lambda _: qdrant)

    with TestClient(create_app(settings)):
        assert created_indexes == EXPECTED_INDEXES


def test_ensure_steps_can_be_repeated(
    store: QdrantVectorStore, created_indexes: list[tuple[str, Any]]
) -> None:
    async def run() -> VectorStoreStatus:
        await store.ensure_collection()
        await store.ensure_payload_indexes()
        await store.add([REFUND_CHUNK])
        await store.ensure_collection()
        await store.ensure_payload_indexes()
        return await store.status()

    assert asyncio.run(run()).points_count == 1
    assert created_indexes == EXPECTED_INDEXES * 2


@pytest.mark.parametrize(
    ("field", "value"),
    list(zip(INDEXED_KEYWORD_FIELDS, ["business", "billing", "refund-policy"], strict=True)),
)
def test_indexed_keys_match_the_stored_payload(
    store: QdrantVectorStore, qdrant: AsyncQdrantClient, field: str, value: str
) -> None:
    async def count_matches(key: str) -> int:
        condition = models.FieldCondition(key=key, match=models.MatchValue(value=value))
        result = await qdrant.count(COLLECTION, count_filter=models.Filter(must=[condition]))
        return result.count

    async def run() -> tuple[int, int]:
        await store.ensure_collection()
        await store.add([REFUND_CHUNK])
        return await count_matches(field), await count_matches(field.removeprefix("metadata."))

    assert asyncio.run(run()) == (1, 0)


def test_status_of_missing_collection_creates_nothing(
    store: QdrantVectorStore, qdrant: AsyncQdrantClient
) -> None:
    async def run() -> tuple[VectorStoreStatus, list[models.CollectionDescription]]:
        return await store.status(), (await qdrant.get_collections()).collections

    status, collections = asyncio.run(run())

    assert status == VectorStoreStatus(reachable=True, collection_exists=False)
    assert collections == []


def test_status_gives_up_on_a_slow_qdrant(
    store: QdrantVectorStore, qdrant: AsyncQdrantClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def hang(*_: object) -> bool:
        await asyncio.sleep(60)
        return True

    monkeypatch.setattr("app.rag.qdrant.STATUS_TIMEOUT", 0.01)
    monkeypatch.setattr(qdrant, "collection_exists", hang)

    assert asyncio.run(store.status()) == VectorStoreStatus(reachable=False)


def test_status_keeps_what_it_learned_when_the_count_fails(
    store: QdrantVectorStore, qdrant: AsyncQdrantClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def fail(*_: object) -> models.CountResult:
        raise ConnectionError("connection dropped")

    async def run() -> VectorStoreStatus:
        await store.ensure_collection()
        monkeypatch.setattr(qdrant, "count", fail)
        return await store.status()

    assert asyncio.run(run()) == VectorStoreStatus(reachable=True, collection_exists=True)
