import asyncio
from typing import Any

import anthropic
import httpx2
import pytest
from fastapi.testclient import TestClient
from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage
from langchain_core.outputs import ChatResult

from app.agent import LangGraphOrchestrator
from app.agent.prompts import REWRITE_PROMPT
from app.api.deps import get_orchestrator
from app.rag import ConfidenceGate, Document, RetrievedDocument, Retriever, SearchFilter
from tests.conftest import FakeChatModel, FakeVectorStore, make_message
from tests.test_chat_stream import parse_sse

REFUND_ARTICLE = RetrievedDocument(
    id="chunk-1",
    content="Annual plans can be refunded within 30 days. Monthly plans are not refundable.",
    score=0.9,
    metadata={"doc_id": "refund-policy", "section": "Monthly plans", "tiers": ["pro"]},
)
FIRST_QUESTION = "What is the refund window for annual plans?"
FIRST_ANSWER = "Annual plans can be refunded within 30 days [refund-policy > Monthly plans]."
STANDALONE = "What is the refund window for monthly plans?"


class RecordingStore(FakeVectorStore):
    """Records the query of every search."""

    def __init__(self, documents: list[RetrievedDocument]) -> None:
        super().__init__(documents)
        self.queries: list[str] = []

    async def search(
        self, query: str, top_k: int, metadata_filter: SearchFilter | None = None
    ) -> list[RetrievedDocument]:
        self.queries.append(query)
        return await super().search(query, top_k, metadata_filter)

    async def add(self, documents: list[Document]) -> None:
        pass


class FailingChatModel(FakeChatModel):
    """Raises `error`, or hangs past any timeout when `error` is None."""

    error: Exception | None = None

    async def _agenerate(
        self, messages: list[BaseMessage], *args: Any, **kwargs: Any
    ) -> ChatResult:
        self.requests.append(list(messages))
        if self.error is None:
            await asyncio.sleep(60)
        raise self.error


def use(
    client: TestClient, rewriter: FakeChatModel, *answers: str
) -> tuple[RecordingStore, FakeChatModel]:
    store = RecordingStore([REFUND_ARTICLE])
    llm = FakeChatModel(responses=[make_message(FIRST_ANSWER), *map(make_message, answers)])
    orchestrator = LangGraphOrchestrator(
        Retriever(store, default_k=4),
        ConfidenceGate(0.0),
        llm,
        rewriter=rewriter,
        rewrite_timeout=0.05,
    )
    client.app.dependency_overrides[get_orchestrator] = lambda: orchestrator
    return store, llm


def chat(client: TestClient, message: str) -> dict[str, Any]:
    response = client.post("/api/chat", json={"message": message, "conversation_id": "c1"})
    assert response.status_code == 200
    return response.json()


def rewrite_step(body: dict[str, Any]) -> dict[str, Any]:
    [step] = [s for s in body["steps"] if s["name"] == "rewrite_query"]
    return step["detail"]


def test_follow_up_is_rewritten_before_retrieval(client: TestClient) -> None:
    rewriter = FakeChatModel(responses=[make_message(STANDALONE)])
    store, llm = use(client, rewriter, "Monthly plans aren't refundable.")
    chat(client, FIRST_QUESTION)

    body = chat(client, "And for monthly plans?")

    # Retrieval (and so the gate) used the rewritten question...
    assert store.queries == [FIRST_QUESTION, STANDALONE]
    assert rewrite_step(body) == {"rewritten_query": STANDALONE, "changed": True}
    # ...from the instruction, the earlier turn and the new message.
    [request] = rewriter.requests
    assert request[0] == SystemMessage(REWRITE_PROMPT)
    assert FIRST_QUESTION in request[1].content and FIRST_ANSWER in request[1].content
    assert "<latest_message>And for monthly plans?</latest_message>" in request[1].content
    # The answer step still gets the customer's own words and the full history.
    answer_request = llm.requests[1]
    assert isinstance(answer_request[-1], HumanMessage)
    assert answer_request[-1].content.endswith("\n\nAnd for monthly plans?")
    assert STANDALONE not in answer_request[-1].content
    assert len(answer_request) == 4  # system, first question, first answer, follow-up


def test_rewrite_step_is_streamed(client: TestClient) -> None:
    rewriter = FakeChatModel(responses=[make_message(STANDALONE)])
    use(client, rewriter, "Monthly plans aren't refundable.")
    chat(client, FIRST_QUESTION)

    response = client.post(
        "/api/chat/stream", json={"message": "And for monthly plans?", "conversation_id": "c1"}
    )

    steps = [data for event, data in parse_sse(response.text) if event == "step"]
    assert steps[:2] == [
        {"id": "rewrite_query", "name": "Understanding your question", "status": "running",
         "detail": None},
        {"id": "rewrite_query", "name": "Understanding your question", "status": "done",
         "detail": {"rewritten_query": STANDALONE, "changed": True}},
    ]  # fmt: skip


def test_first_turn_makes_no_rewrite_call(client: TestClient) -> None:
    rewriter = FakeChatModel(responses=[])
    store, _ = use(client, rewriter)

    body = chat(client, FIRST_QUESTION)

    assert rewriter.requests == []
    assert store.queries == [FIRST_QUESTION]
    assert [s["name"] for s in body["steps"]][0] == "retrieve"


@pytest.mark.parametrize(
    ("error", "fallback"),
    [
        (anthropic.APIConnectionError(request=httpx2.Request("POST", "https://x")), "error"),
        (None, "timeout"),  # hangs past the 0.05 s rewrite timeout
    ],
)
def test_failing_rewrite_falls_back_to_the_original_message(
    client: TestClient, caplog: pytest.LogCaptureFixture, error: Exception | None, fallback: str
) -> None:
    rewriter = FailingChatModel(responses=[], error=error)
    store, _ = use(client, rewriter, "Monthly plans aren't refundable.")
    chat(client, FIRST_QUESTION)

    body = chat(client, "And for monthly plans?")

    assert body["reply"] == "Monthly plans aren't refundable."
    assert store.queries[-1] == "And for monthly plans?"
    assert rewrite_step(body) == {
        "rewritten_query": "And for monthly plans?",
        "changed": False,
        "fallback": fallback,
    }
    assert "Query rewrite" in caplog.text


def test_standalone_question_comes_back_unchanged(client: TestClient) -> None:
    rewriter = FakeChatModel(responses=[make_message(STANDALONE)])
    store, _ = use(client, rewriter, "Monthly plans aren't refundable.")
    chat(client, FIRST_QUESTION)

    body = chat(client, STANDALONE)

    assert store.queries[-1] == STANDALONE
    assert rewrite_step(body) == {"rewritten_query": STANDALONE, "changed": False}
