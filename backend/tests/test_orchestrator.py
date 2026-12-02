import asyncio
from typing import Any

import anthropic
import httpx2
import pytest
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

from app.agent import AgentError, LangGraphOrchestrator, build_chat_model
from app.agent.llm import FALLBACK_BETA
from app.agent.prompts import REFUSAL_REPLY
from app.core.config import Settings
from app.rag import RetrievedDocument
from tests.conftest import FakeChatModel, FakeVectorStore, make_message

REFUND_ARTICLE = RetrievedDocument(
    id="refunds", content="Refunds are issued within 5 business days.", score=0.9
)


def make_orchestrator(llm: FakeChatModel) -> LangGraphOrchestrator:
    return LangGraphOrchestrator(FakeVectorStore([REFUND_ARTICLE]), llm, top_k=4)


def test_run_retrieves_then_generates() -> None:
    llm = FakeChatModel(responses=[make_message("Refunds take up to 5 business days.")])

    result = asyncio.run(make_orchestrator(llm).run("When is my refund?", "c1"))

    assert result.reply == "Refunds take up to 5 business days."
    assert [source.id for source in result.sources] == ["refunds"]
    assert [step.name for step in result.steps] == ["retrieve", "generate"]
    assert result.steps[1].detail["output_tokens"] == 20

    system, user = llm.requests[0]
    assert isinstance(system, SystemMessage)
    assert "<knowledge_base>" in user.content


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
    assert payload["betas"] == [FALLBACK_BETA]
    assert payload["fallbacks"] == "default"
    assert payload["cache_control"] == {"type": "ephemeral"}
