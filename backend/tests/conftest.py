import asyncio
import importlib
import sys
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from pydantic import Field
from qdrant_client import AsyncQdrantClient

from app.core.config import Settings
from app.main import create_app
from app.rag import (
    Document,
    QdrantVectorStore,
    RetrievedDocument,
    SearchFilter,
    VectorStoreStatus,
)
from app.tools import CustomerData


@pytest.fixture
def settings() -> Settings:
    return Settings(
        _env_file=None,
        qdrant_url="http://qdrant.test",
        qdrant_api_key="test-qdrant-key",
        anthropic_api_key="test-key",
    )


@pytest.fixture
def client(settings: Settings, monkeypatch: pytest.MonkeyPatch) -> Iterator[TestClient]:
    # Use an embedded, in-memory Qdrant instead of the real cluster.
    monkeypatch.setattr("app.main.build_qdrant_client", lambda _: AsyncQdrantClient(":memory:"))

    with TestClient(create_app(settings)) as test_client:
        yield test_client


KB_DIR = Path(__file__).resolve().parents[2] / "brightwave-kb"


def load_kb_documents() -> list[Document]:
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(sys, "dont_write_bytecode", True)
        patch.syspath_prepend(str(KB_DIR / "scripts"))
        loader = importlib.import_module("load_to_backend")
        return [Document(**loader.to_document(chunk)) for chunk in loader.chunk_all(KB_DIR)]


@pytest.fixture(scope="session")
def kb_store() -> QdrantVectorStore:
    """In-memory Qdrant holding every real KB chunk. Embedded once per test run."""
    store = QdrantVectorStore(AsyncQdrantClient(":memory:"), "kb", "BAAI/bge-small-en-v1.5")

    async def load() -> None:
        await store.ensure_collection()
        await store.add(load_kb_documents())

    asyncio.run(load())
    return store


@pytest.fixture
def customers() -> CustomerData:
    """The mock customer records in brightwave-kb/data/customers.json."""
    return asyncio.run(CustomerData.load())


class FakeVectorStore:
    def __init__(self, documents: list[RetrievedDocument] | None = None) -> None:
        self.documents = documents or []

    async def add(self, documents: list[Document]) -> None:
        pass

    async def search(
        self, query: str, top_k: int, metadata_filter: SearchFilter | None = None
    ) -> list[RetrievedDocument]:
        documents = self.documents
        if metadata_filter and metadata_filter.category is not None:
            documents = [d for d in documents if d.category == metadata_filter.category]
        if metadata_filter and metadata_filter.tier is not None:
            documents = [d for d in documents if metadata_filter.tier in d.tiers]
        return documents[:top_k]

    async def status(self) -> VectorStoreStatus:
        return VectorStoreStatus(
            reachable=True, collection_exists=True, points_count=len(self.documents)
        )


class FakeChatModel(BaseChatModel):
    """Returns canned replies and records the messages it was sent."""

    responses: list[AIMessage]
    requests: list[list[BaseMessage]] = Field(default_factory=list)

    @property
    def _llm_type(self) -> str:
        return "fake"

    def _generate(self, messages: list[BaseMessage], *args: Any, **kwargs: Any) -> ChatResult:
        self.requests.append(list(messages))
        return ChatResult(generations=[ChatGeneration(message=self.responses.pop(0))])


class ToolCallingModel(FakeChatModel):
    """FakeChatModel that accepts tools and records how they were bound."""

    bindings: list[dict[str, Any]] = Field(default_factory=list)

    def bind_tools(self, tools: Any, **kwargs: Any) -> "ToolCallingModel":
        self.bindings.append({"tools": [tool.name for tool in tools], **kwargs})
        return self


def make_message(text: str = "", stop_reason: str = "end_turn") -> AIMessage:
    content: list[str | dict] = [{"type": "thinking", "thinking": "", "signature": "sig"}]
    if text:
        content.append({"type": "text", "text": text})

    return AIMessage(
        content=content,
        response_metadata={"model_name": "claude-opus-5-5", "stop_reason": stop_reason},
        usage_metadata={"input_tokens": 100, "output_tokens": 20, "total_tokens": 120},
    )
