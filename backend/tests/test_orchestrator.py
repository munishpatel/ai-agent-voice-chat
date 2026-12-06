import asyncio
from typing import Any

import anthropic
import httpx2
import pytest
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

from app.agent import AgentError, LangGraphOrchestrator, build_chat_model
from app.agent.prompts import FALLBACK_REPLY, REFUSAL_REPLY, SYSTEM_PROMPT
from app.core.config import Settings
from app.rag import ConfidenceGate, RetrievedDocument, Retriever
from tests.conftest import FakeChatModel, FakeVectorStore, make_message

REFUND_ARTICLE = RetrievedDocument(
    id="chunk-1",
    content="Refunds are issued within 5 business days.",
    score=0.9,
    metadata={
        "doc_id": "refund-policy",
        "section": "Processing time",
        "tiers": ["pro", "business"],
    },
)


def make_orchestrator(
    llm: FakeChatModel,
    documents: list[RetrievedDocument] | None = None,
    min_score: float = 0.0,
) -> LangGraphOrchestrator:
    store = FakeVectorStore([REFUND_ARTICLE] if documents is None else documents)
    return LangGraphOrchestrator(Retriever(store, default_k=4), ConfidenceGate(min_score), llm)


def test_run_retrieves_then_generates() -> None:
    llm = FakeChatModel(responses=[make_message("Refunds take up to 5 business days.")])

    result = asyncio.run(make_orchestrator(llm).run("When is my refund?", "c1"))

    assert result.reply == "Refunds take up to 5 business days."
    assert [(s.doc_id, s.section, s.score) for s in result.sources] == [
        ("refund-policy", "Processing time", 0.9)
    ]
    assert [step.name for step in result.steps] == ["retrieve", "gate", "generate"]
    assert result.steps[1].detail == {
        "decision": "answer",
        "top_score": 0.9,
        "reason": "top score 0.900 meets 0.000",
    }
    assert result.steps[2].detail["output_tokens"] == 20

    system, user = llm.requests[0]
    assert system == SystemMessage(SYSTEM_PROMPT)
    assert user.content == (
        "<policy_excerpts>\n"
        '<excerpt doc_id="refund-policy" section="Processing time" tiers="pro, business">\n'
        "Refunds are issued within 5 business days.\n"
        "</excerpt>\n"
        "</policy_excerpts>\n\n"
        "When is my refund?"
    )


@pytest.mark.parametrize(
    ("documents", "min_score", "top_score"),
    [([], 0.0, None), ([REFUND_ARTICLE], 0.95, 0.9)],
    ids=["no-chunks", "below-min-score"],
)
def test_low_confidence_falls_back_without_calling_the_llm(
    documents: list[RetrievedDocument], min_score: float, top_score: float | None
) -> None:
    llm = FakeChatModel(responses=[])

    result = asyncio.run(make_orchestrator(llm, documents, min_score).run("HIPAA?", "c1"))

    assert llm.requests == []
    assert result.reply == FALLBACK_REPLY
    assert result.sources == []
    assert [step.name for step in result.steps] == ["retrieve", "gate", "fallback"]
    assert result.steps[1].detail["decision"] == "low_confidence"
    assert result.steps[1].detail["top_score"] == top_score


def test_turn_after_a_fallback_sees_the_fallback_reply() -> None:
    llm = FakeChatModel(responses=[make_message("Refunds take 5 business days.")])
    orchestrator = make_orchestrator(llm, min_score=0.95)

    async def two_turns() -> None:
        await orchestrator.run("Is it HIPAA compliant?", "c1")
        orchestrator._gate = ConfidenceGate(min_score=0.0)
        await orchestrator.run("When is my refund?", "c1")

    asyncio.run(two_turns())

    [request] = llm.requests
    history = request[1:]  # skip the system prompt
    assert [type(m) for m in history] == [HumanMessage, AIMessage, HumanMessage]
    assert history[1].content == FALLBACK_REPLY


def test_system_prompt_carries_the_domain_rules() -> None:
    for fact in ["Brightwave", "2026-12-01", "$250", "Billing Admin", "[doc_id > section]"]:
        assert fact in SYSTEM_PROMPT


def test_conversation_history_is_kept_per_conversation() -> None:
    llm = FakeChatModel(responses=[make_message("First answer"), make_message("Second answer")])
    orchestrator = make_orchestrator(llm)

    async def two_turns() -> None:
        await orchestrator.run("First question", "c1")
        await orchestrator.run("Second question", "c1")

    asyncio.run(two_turns())

    history = llm.requests[1][1:]  # skip the system prompt
    assert [type(m) for m in history] == [HumanMessage, AIMessage, HumanMessage]
    # The assistant turn is replayed unchanged, thinking block included.
    assert history[1].content[0]["type"] == "thinking"


def test_refusal_returns_safe_reply() -> None:
    llm = FakeChatModel(responses=[make_message(stop_reason="refusal")])

    result = asyncio.run(make_orchestrator(llm).run("Something unsafe", "c1"))

    assert result.reply == REFUSAL_REPLY


def test_llm_failure_raises_agent_error() -> None:
    request = httpx2.Request("POST", "https://api.anthropic.com/v1/messages")

    class FailingChatModel(FakeChatModel):
        def _generate(self, *args: Any, **kwargs: Any):
            raise anthropic.APIConnectionError(request=request)

    with pytest.raises(AgentError) as exc_info:
        asyncio.run(make_orchestrator(FailingChatModel(responses=[])).run("Hi", "c1"))

    assert exc_info.value.retryable


def test_chat_model_request_uses_configured_options(settings: Settings) -> None:
    llm = build_chat_model(settings)

    payload = llm._get_request_payload([HumanMessage("Hi")])

    assert payload["model"] == "claude-haiku-5-5"
    assert payload["output_config"] == {"effort": "medium"}
    assert "betas" not in payload
    assert "fallbacks" not in payload
    assert payload["cache_control"] == {"type": "ephemeral"}
