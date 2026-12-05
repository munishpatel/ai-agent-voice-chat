import asyncio
import importlib
import sys
from collections.abc import Iterator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from qdrant_client import AsyncQdrantClient

from app.api.deps import get_retriever
from app.core.config import Settings
from app.main import create_app
from app.rag import Document, QdrantVectorStore, RetrievedDocument, Retriever, SearchFilter

KB_DIR = Path(__file__).resolve().parents[2] / "brightwave-kb"

# An unfiltered search ranks the enterprise guide in the top 4 for each of these.
ENTERPRISE_FLAVOURED_QUERIES = [
    "SCIM provisioning",
    "dedicated customer success manager",
    "24/7 priority support",
    "How do I add more seats?",
]


def load_kb_documents() -> list[Document]:
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(sys, "dont_write_bytecode", True)
        patch.syspath_prepend(str(KB_DIR / "scripts"))
        loader = importlib.import_module("load_to_backend")
        return [Document(**loader.to_document(chunk)) for chunk in loader.chunk_all(KB_DIR)]


@pytest.fixture(scope="module")
def kb_store() -> QdrantVectorStore:
    """In-memory Qdrant holding every real KB chunk. Embedded once for this module."""
    store = QdrantVectorStore(AsyncQdrantClient(":memory:"), "kb", "BAAI/bge-small-en-v1.5")

    async def load() -> None:
        await store.ensure_collection()
        await store.add(load_kb_documents())

    asyncio.run(load())
    return store


@pytest.fixture
def retriever(kb_store: QdrantVectorStore) -> Retriever:
    return Retriever(kb_store, default_k=4)


@pytest.mark.parametrize("query", ENTERPRISE_FLAVOURED_QUERIES)
def test_pro_guide_search_never_returns_the_enterprise_guide(
    retriever: Retriever, query: str
) -> None:
    unfiltered = asyncio.run(retriever.retrieve(query))
    pro_guides = asyncio.run(retriever.retrieve_tier_guide(query, "pro"))

    assert "guide-enterprise" in {doc.doc_id for doc in unfiltered}
    assert len(pro_guides) == 2
    assert {doc.doc_id for doc in pro_guides} == {"guide-pro"}
    assert all(doc.category == "guide" and "pro" in doc.tiers for doc in pro_guides)


@pytest.mark.parametrize("tier", ["free", "pro", "business", "enterprise"])
def test_tier_guide_search_returns_only_that_tiers_guide(retriever: Retriever, tier: str) -> None:
    guides = asyncio.run(retriever.retrieve_tier_guide("What should I set up first?", tier, k=10))

    assert guides
    assert {doc.doc_id for doc in guides} == {f"guide-{tier}"}


def test_retrieve_has_no_tier_filter_and_uses_default_k(retriever: Retriever) -> None:
    results = asyncio.run(retriever.retrieve("Can I get a refund?"))

    assert len(results) == 4
    assert any(doc.category != "guide" for doc in results)
    assert len(asyncio.run(retriever.retrieve("Can I get a refund?", k=7))) == 7


def test_results_carry_metadata_fields_and_sorted_scores(retriever: Retriever) -> None:
    results = asyncio.run(retriever.retrieve("How long do refunds take?", k=5))

    scores = [doc.score for doc in results]
    assert scores == sorted(scores, reverse=True)
    for doc in results:
        assert doc.doc_id == doc.metadata["doc_id"]
        assert doc.section == doc.metadata["section"]
        assert doc.title == doc.metadata["title"]
        assert doc.category == doc.metadata["category"]
        assert doc.tiers == doc.metadata["tiers"]


@pytest.mark.parametrize(
    ("metadata_filter", "matches"),
    [
        (SearchFilter(category="billing"), lambda d: d.category == "billing"),
        (SearchFilter(tier="enterprise"), lambda d: "enterprise" in d.tiers),
        (
            SearchFilter(category="guide", tier="business"),
            lambda d: d.doc_id == "guide-business",
        ),
        (SearchFilter(), lambda d: True),
    ],
    ids=["category", "tier", "category-and-tier", "empty"],
)
def test_vector_store_search_applies_metadata_filter(
    kb_store: QdrantVectorStore, metadata_filter: SearchFilter, matches
) -> None:
    results = asyncio.run(kb_store.search("How do I cancel?", 10, metadata_filter))

    assert results
    assert all(matches(doc) for doc in results)


def test_vector_store_search_with_no_match_returns_nothing(kb_store: QdrantVectorStore) -> None:
    assert asyncio.run(kb_store.search("SSO", 4, SearchFilter(category="guide", tier="nope"))) == []


def test_retrieved_document_fields_without_kb_metadata() -> None:
    doc = RetrievedDocument(id="x", content="Text", score=0.5, metadata={"tiers": "pro"})

    assert (doc.doc_id, doc.section, doc.title, doc.category) == (None, None, None, None)
    assert doc.tiers == []
    # Round-trips through model_dump, as the agent state does.
    assert RetrievedDocument(**doc.model_dump()) == doc


@pytest.fixture
def debug_client(
    settings: Settings, kb_store: QdrantVectorStore, monkeypatch: pytest.MonkeyPatch
) -> Iterator[TestClient]:
    monkeypatch.setattr("app.main.build_qdrant_client", lambda _: AsyncQdrantClient(":memory:"))
    app = create_app(settings.model_copy(update={"debug": True}))
    app.dependency_overrides[get_retriever] = lambda: Retriever(kb_store, default_k=4)
    with TestClient(app) as test_client:
        yield test_client


def test_debug_search_returns_both_result_sets(debug_client: TestClient) -> None:
    response = debug_client.get(
        "/api/debug/search", params={"q": "dedicated customer success manager", "tier": "pro"}
    )

    assert response.status_code == 200
    body = response.json()
    assert (body["query"], body["tier"]) == ("dedicated customer success manager", "pro")
    assert len(body["results"]) == 4
    assert "guide-enterprise" in {hit["doc_id"] for hit in body["results"]}
    assert [hit["doc_id"] for hit in body["tier_guides"]] == ["guide-pro", "guide-pro"]
    for hit in body["results"] + body["tier_guides"]:
        assert isinstance(hit["score"], float)
        assert {"id", "content", "section", "title", "category", "tiers"} <= hit.keys()


@pytest.mark.parametrize(
    "params", [{"q": "SSO", "tier": "platinum"}, {"q": "", "tier": "pro"}, {"tier": "pro"}]
)
def test_debug_search_validates_query(debug_client: TestClient, params: dict[str, str]) -> None:
    assert debug_client.get("/api/debug/search", params=params).status_code == 422


def test_debug_search_is_not_mounted_by_default(client: TestClient) -> None:
    assert client.app.state.settings.debug is False
    response = client.get("/api/debug/search", params={"q": "SSO", "tier": "pro"})

    assert response.status_code == 404
