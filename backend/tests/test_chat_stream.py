import asyncio
import json
from collections.abc import AsyncIterator
from typing import Any

import anthropic
import anyio
import httpx2
import pytest
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessageChunk
from langchain_core.outputs import ChatGenerationChunk

from app.agent import LangGraphOrchestrator, build_chat_model
from app.agent.prompts import FALLBACK_REPLY
from app.api.deps import get_orchestrator
from app.api.routes.chat import sse_events
from app.core.config import Settings
from app.rag import ConfidenceGate, RetrievedDocument, Retriever
from tests.conftest import FakeChatModel, FakeVectorStore, make_message

REFUND_ARTICLE = RetrievedDocument(
    id="chunk-1",
    content="Refunds are issued within 5 business days.",
    score=0.9,
    metadata={"doc_id": "refund-policy", "section": "Processing time", "tiers": ["pro"]},
)
PLANS_ARTICLE = RetrievedDocument(
    id="chunk-2",
    content="Pro costs $12 per seat.",
    score=0.7,
    metadata={"doc_id": "plans-and-tiers", "section": "Plan overview", "tiers": ["pro"]},
)
REPLY_PIECES = ["Refunds ", "take 5 ", "business days ", "[refund-policy > Processing time]."]


class StreamingChatModel(FakeChatModel):
    """Streams `pieces` as Claude does: an empty message start, thinking, text, stop reason."""

    pieces: list[str] = REPLY_PIECES
    streamed: int = 0

    async def _astream(self, messages: Any, *args: Any, **kwargs: Any) -> AsyncIterator[Any]:
        self.requests.append(list(messages))
        yield ChatGenerationChunk(message=AIMessageChunk(content=""))  # message_start
        yield ChatGenerationChunk(
            message=AIMessageChunk(
                content=[{"type": "thinking", "thinking": "", "signature": "sig", "index": 0}]
            )
        )
        for piece in self.pieces:
            self.streamed += 1
            yield ChatGenerationChunk(
                message=AIMessageChunk(content=[{"type": "text", "text": piece, "index": 1}])
            )
            await asyncio.sleep(0)
        yield ChatGenerationChunk(
            message=AIMessageChunk(
                content=[],
                response_metadata={"model_name": "claude-haiku-5-5", "stop_reason": "end_turn"},
                usage_metadata={"input_tokens": 100, "output_tokens": 20, "total_tokens": 120},
            )
        )


def make_orchestrator(
    llm: FakeChatModel, documents: list[RetrievedDocument], min_score: float = 0.0
) -> LangGraphOrchestrator:
    retriever = Retriever(FakeVectorStore(documents), default_k=4)
    return LangGraphOrchestrator(retriever, ConfidenceGate(min_score), llm)


def parse_sse(body: str) -> list[tuple[str, dict[str, Any]]]:
    events = []
    for block in body.strip().split("\n\n"):
        fields = dict(line.split(": ", 1) for line in block.splitlines())
        events.append((fields["event"], json.loads(fields["data"])))
    return events


def labels(events: list[tuple[str, dict[str, Any]]]) -> list[str]:
    """Event names, with each step's name and status, and repeated tokens collapsed."""
    out: list[str] = []
    for name, data in events:
        label = f"step:{data['name']}:{data['status']}" if name == "step" else name
        if not (label == "token" and out and out[-1] == "token"):
            out.append(label)
    return out


def stream_turn(
    client: TestClient, orchestrator: LangGraphOrchestrator, **body: str
) -> list[tuple[str, dict[str, Any]]]:
    client.app.dependency_overrides[get_orchestrator] = lambda: orchestrator
    response = client.post("/api/chat/stream", json={"message": "When is my refund?", **body})

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    assert response.headers["cache-control"] == "no-cache"
    assert response.headers["x-accel-buffering"] == "no"
    return parse_sse(response.text)


def test_answer_streams_events_in_order(client: TestClient) -> None:
    llm = StreamingChatModel(responses=[])
    events = stream_turn(
        client, make_orchestrator(llm, [REFUND_ARTICLE, PLANS_ARTICLE]), conversation_id="c1"
    )

    assert labels(events) == [
        "conversation",
        "step:retrieve:running",
        "step:retrieve:done",
        "step:gate:done",
        "citation",
        "citation",
        "token",
        "step:generate:done",
        "done",
    ]
    data = {name: payload for name, payload in events}
    assert events[0][1] == {"conversation_id": "c1"}
    assert [payload for name, payload in events if name == "citation"] == [
        {"doc_id": "refund-policy", "section": "Processing time", "score": 0.9},
        {"doc_id": "plans-and-tiers", "section": "Plan overview", "score": 0.7},
    ]
    # One token event per streamed text chunk; thinking is never streamed.
    assert [payload["text"] for name, payload in events if name == "token"] == REPLY_PIECES
    assert events[1][1] == {
        "id": "retrieve",
        "name": "retrieve",
        "status": "running",
        "detail": None,
    }
    assert events[3][1]["detail"]["decision"] == "answer"
    assert data["step"]["detail"]["output_tokens"] == 20  # the last step: generate
    assert data["done"]["message_id"]


def test_new_conversation_gets_an_id(client: TestClient) -> None:
    events = stream_turn(client, make_orchestrator(StreamingChatModel(responses=[]), []))

    assert events[0][0] == "conversation"
    assert events[0][1]["conversation_id"]


def test_low_confidence_streams_the_fallback_without_calling_the_llm(client: TestClient) -> None:
    llm = StreamingChatModel(responses=[])
    events = stream_turn(client, make_orchestrator(llm, [REFUND_ARTICLE], min_score=0.95))

    assert labels(events) == [
        "conversation",
        "step:retrieve:running",
        "step:retrieve:done",
        "step:gate:done",
        "token",
        "step:fallback:done",
        "done",
    ]
    assert "".join(payload["text"] for name, payload in events if name == "token") == (
        FALLBACK_REPLY
    )
    assert len([name for name, _ in events if name == "token"]) > 1
    assert llm.requests == []


@pytest.mark.parametrize(
    ("error", "code", "retryable"),
    [
        (
            anthropic.APIConnectionError(
                request=httpx2.Request("POST", "https://api.anthropic.com/v1/messages")
            ),
            "agent_error",
            True,
        ),
        (RuntimeError("boom"), "internal_error", False),
    ],
    ids=["llm-unavailable", "unexpected"],
)
def test_failure_ends_with_an_error_event(
    client: TestClient, error: Exception, code: str, retryable: bool
) -> None:
    class FailingChatModel(StreamingChatModel):
        async def _astream(self, *args: Any, **kwargs: Any) -> AsyncIterator[Any]:
            raise error
            yield

    events = stream_turn(
        client, make_orchestrator(FailingChatModel(responses=[]), [REFUND_ARTICLE])
    )

    name, payload = events[-1]
    assert name == "error"
    assert (payload["code"], payload["retryable"]) == (code, retryable)
    assert "boom" not in payload["message"]
    assert "done" not in [name for name, _ in events]


def test_client_disconnect_stops_generation() -> None:
    """Starlette cancels the response task when the client disconnects."""
    llm = StreamingChatModel(responses=[], pieces=[f"word{i} " for i in range(1000)])
    orchestrator = make_orchestrator(llm, [REFUND_ARTICLE])

    async def connected() -> bool:
        return False

    async def disconnect_after_two_tokens() -> None:
        events = sse_events(orchestrator.stream("When is my refund?", "c1"), connected)
        async with anyio.create_task_group() as response_task:

            async def send_to_client() -> None:
                tokens = 0
                async for chunk in events:
                    tokens += chunk.startswith("event: token")
                    if tokens == 2:
                        response_task.cancel_scope.cancel()

            response_task.start_soon(send_to_client)
        streamed_at_disconnect = llm.streamed
        await asyncio.sleep(0.05)
        assert llm.streamed == streamed_at_disconnect

    asyncio.run(disconnect_after_two_tokens())

    assert llm.streamed < 10


def test_closing_the_stream_stops_generation() -> None:
    llm = StreamingChatModel(responses=[], pieces=[f"word{i} " for i in range(1000)])
    orchestrator = make_orchestrator(llm, [REFUND_ARTICLE])

    async def read_two_tokens() -> None:
        stream = orchestrator.stream("When is my refund?", "c1")
        tokens = 0
        async for event in stream:
            tokens += event.event == "token"
            if tokens == 2:
                break
        await stream.aclose()  # what the route does when the client disconnects
        await asyncio.sleep(0.05)

    asyncio.run(read_two_tokens())

    assert llm.streamed < 10


def test_streamed_reply_is_replayed_without_empty_text(
    client: TestClient, settings: Settings
) -> None:
    """Claude rejects an assistant turn with an empty text block (HTTP 400)."""
    llm = StreamingChatModel(responses=[make_message("Monthly plans aren't refundable.")])
    orchestrator = make_orchestrator(llm, [REFUND_ARTICLE])
    stream_turn(client, orchestrator, conversation_id="c1")

    response = client.post("/api/chat", json={"message": "And monthly?", "conversation_id": "c1"})

    assert response.status_code == 200
    # Format the replayed history exactly as ChatAnthropic would send it to Claude.
    payload = build_chat_model(settings)._get_request_payload(llm.requests[1])
    [assistant_turn] = [m for m in payload["messages"] if m["role"] == "assistant"]
    assert [block["type"] for block in assistant_turn["content"]] == ["thinking", "text"]
    assert all(block.get("text") != "" for block in assistant_turn["content"])
    assert assistant_turn["content"][0]["signature"] == "sig"


def test_stream_and_chat_share_the_conversation(client: TestClient) -> None:
    # /api/chat doesn't stream, so its turn uses the canned (non-streaming) response.
    llm = StreamingChatModel(responses=[make_message("Pro is the same.")])
    orchestrator = make_orchestrator(llm, [REFUND_ARTICLE])
    stream_turn(client, orchestrator, conversation_id="c1")

    response = client.post("/api/chat", json={"message": "And for Pro?", "conversation_id": "c1"})

    assert response.status_code == 200
    assert response.json()["reply"] == "Pro is the same."
    history = llm.requests[1][1:]  # skip the system prompt
    assert [m.type for m in history] == ["human", "ai", "human"]
    assert history[1].text == "".join(REPLY_PIECES)
    assert [step["name"] for step in response.json()["steps"]] == ["retrieve", "gate", "generate"]
