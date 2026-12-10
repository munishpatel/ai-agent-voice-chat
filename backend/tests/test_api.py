import json

import pytest
from fastapi.testclient import TestClient
from qdrant_client import AsyncQdrantClient

from app.agent import AgentError, AgentResult, AgentStep
from app.agent.prompts import NO_EXCERPTS
from app.api.deps import get_orchestrator
from app.core.config import Settings
from app.main import create_app
from app.rag import RetrievedDocument
from tests.conftest import ToolCallingModel, make_message

REFUND_ARTICLE = RetrievedDocument(
    id="refunds", content="Refunds take 5 days.", metadata={"category": "billing"}, score=0.9
)


class StubOrchestrator:
    def __init__(self, error: AgentError | None = None) -> None:
        self.error = error

    async def run(self, message: str, conversation_id: str) -> AgentResult:
        if self.error:
            raise self.error
        return AgentResult(
            reply=f"echo: {message}",
            sources=[REFUND_ARTICLE],
            steps=[AgentStep(name="generate")],
        )


def use_orchestrator(client: TestClient, orchestrator: StubOrchestrator) -> None:
    client.app.dependency_overrides[get_orchestrator] = lambda: orchestrator


def test_chat_returns_agent_reply(client: TestClient) -> None:
    use_orchestrator(client, StubOrchestrator())

    response = client.post("/api/chat", json={"message": "Where is my order?"})

    assert response.status_code == 200
    body = response.json()
    assert body["conversation_id"]
    assert body["reply"] == "echo: Where is my order?"
    assert body["sources"] == [
        {
            "id": "refunds",
            "doc_id": None,
            "section": None,
            "content": "Refunds take 5 days.",
            "score": 0.9,
            "metadata": {"category": "billing"},
        }
    ]
    assert body["steps"] == [{"name": "generate", "detail": {}}]


def test_chat_keeps_conversation_id(client: TestClient) -> None:
    use_orchestrator(client, StubOrchestrator())

    response = client.post("/api/chat", json={"message": "Hello", "conversation_id": "conv-123"})

    assert response.json()["conversation_id"] == "conv-123"


def test_chat_rejects_empty_message(client: TestClient) -> None:
    response = client.post("/api/chat", json={"message": ""})

    assert response.status_code == 422


def test_chat_maps_retryable_agent_error_to_503(client: TestClient) -> None:
    use_orchestrator(client, StubOrchestrator(AgentError("Busy", retryable=True)))

    response = client.post("/api/chat", json={"message": "Hello"})

    assert response.status_code == 503
    assert response.json() == {"detail": "Busy"}


def test_chat_maps_agent_error_to_502(client: TestClient) -> None:
    use_orchestrator(client, StubOrchestrator(AgentError("Failed")))

    response = client.post("/api/chat", json={"message": "Hello"})

    assert response.status_code == 502


def test_ingest_then_search_documents(client: TestClient) -> None:
    response = client.post(
        "/api/documents",
        json={
            "documents": [
                {"id": "refunds", "content": "Refunds are issued within 5 business days."},
                {"id": "shipping", "content": "Standard shipping takes 3 to 7 days."},
            ]
        },
    )

    assert response.status_code == 201
    assert response.json() == {"ingested": 2}

    vector_store = client.app.state.vector_store
    results = client.portal.call(vector_store.search, "How long until I get my money back?", 1)
    assert [doc.id for doc in results] == ["refunds"]


def test_ingest_stores_scalar_and_list_metadata_unchanged(client: TestClient) -> None:
    metadata = {
        "category": "billing",
        "version": "3.2",
        "chunk_index": 1,
        "weight": 0.5,
        "public": True,
        "tiers": ["pro", "business"],
        "no_tiers": [],
        "mixed": ["1", 1, 0.5, True],
    }

    response = client.post(
        "/api/documents",
        json={"documents": [{"id": "refunds", "content": "Text", "metadata": metadata}]},
    )

    assert response.status_code == 201
    [stored] = client.portal.call(client.app.state.vector_store.search, "Text", 1)
    # Compared as JSON because 1 == True in Python.
    assert json.dumps(stored.metadata) == json.dumps(metadata)


@pytest.mark.parametrize(
    "documents",
    [
        [{"id": "  ", "content": "Text"}],
        [{"id": "refunds", "content": "   "}],
        [{"id": "refunds", "content": "x" * 20_001}],
        [{"id": "refunds", "content": "Text", "metadata": {"nested": {"a": 1}}}],
        [{"id": "refunds", "content": "Text", "metadata": {"nested": [{"a": 1}]}}],
        [{"id": "refunds", "content": "Text", "metadata": {"nested": [["a"]]}}],
        [{"id": "refunds", "content": "Text", "metadata": {"empty": None}}],
        [{"id": str(i), "content": "Text"} for i in range(101)],
        [{"id": "refunds", "content": "One"}, {"id": "refunds", "content": "Two"}],
    ],
    ids=[
        "blank-id",
        "blank-content",
        "content-too-long",
        "dict-metadata",
        "list-of-dicts-metadata",
        "list-of-lists-metadata",
        "null-metadata",
        "too-many-documents",
        "duplicate-ids",
    ],
)
def test_ingest_rejects_invalid_documents(client: TestClient, documents: list[dict]) -> None:
    response = client.post("/api/documents", json={"documents": documents})

    assert response.status_code == 422


def test_chat_low_confidence_end_to_end(
    settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Real graph and an empty in-memory Qdrant: nothing is retrieved, so the gate says low
    # confidence and the agent answers without excerpts.
    llm = ToolCallingModel(responses=[make_message("I don't have that information.")])
    monkeypatch.setattr("app.main.build_qdrant_client", lambda _: AsyncQdrantClient(":memory:"))
    monkeypatch.setattr("app.main.build_chat_model", lambda _: llm)

    with TestClient(create_app(settings)) as client:
        response = client.post("/api/chat", json={"message": "Is the Business plan HIPAA ready?"})

    assert response.status_code == 200
    body = response.json()
    assert body["reply"] == "I don't have that information."
    assert body["sources"] == []
    assert [step["name"] for step in body["steps"]] == ["retrieve", "gate", "generate"]
    assert body["steps"][1]["detail"]["decision"] == "low_confidence"
    assert llm.requests[0][-1].content == f"{NO_EXCERPTS}\n\nIs the Business plan HIPAA ready?"
