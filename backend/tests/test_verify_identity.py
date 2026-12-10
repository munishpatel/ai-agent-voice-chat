import asyncio
import json
from typing import Any

import pytest
from langchain_core.messages import AIMessage, ToolMessage
from pydantic import Field

from app.agent import LangGraphOrchestrator
from app.agent.events import AgentEvent, TokenEvent, ToolEndEvent, ToolStartEvent
from app.rag import ConfidenceGate, RetrievedDocument, Retriever
from app.tools import CustomerData, build_tools
from tests.conftest import FakeChatModel, FakeVectorStore, make_message

REFUND_ARTICLE = RetrievedDocument(
    id="chunk-1",
    content="Refunds are issued within 5 business days.",
    score=0.9,
    metadata={"doc_id": "refund-policy", "section": "Processing time", "tiers": ["pro"]},
)
# A record in brightwave-kb/data/customers.json.
EMAIL, PHONE = "priya@nair-design.example", "4821"
PRIYA = {
    "verified": True,
    "customer_id": "C-1001",
    "name": "Priya Nair",
    "role": "owner",
    "workspace": "nair-design",
}


class ToolCallingModel(FakeChatModel):
    """FakeChatModel that accepts tools and records how they were bound."""

    bindings: list[dict[str, Any]] = Field(default_factory=list)

    def bind_tools(self, tools: Any, **kwargs: Any) -> "ToolCallingModel":
        self.bindings.append({"tools": [tool.name for tool in tools], **kwargs})
        return self


def verify_call(email: str, phone_last4: str, call_id: str = "call-1") -> AIMessage:
    return AIMessage(
        content=[{"type": "text", "text": "Let me check those details."}],
        tool_calls=[
            {
                "name": "verify_identity",
                "args": {"email": email, "phone_last4": phone_last4},
                "id": call_id,
                "type": "tool_call",
            }
        ],
        response_metadata={"model_name": "claude-haiku-5-5", "stop_reason": "tool_use"},
    )


@pytest.fixture
def customers() -> CustomerData:
    return asyncio.run(CustomerData.load())


def make_orchestrator(llm: ToolCallingModel, customers: CustomerData) -> LangGraphOrchestrator:
    retriever = Retriever(FakeVectorStore([REFUND_ARTICLE]), default_k=4)
    return LangGraphOrchestrator(retriever, ConfidenceGate(0.0), llm, tools=build_tools(customers))


def state_of(orchestrator: LangGraphOrchestrator, conversation_id: str) -> dict[str, Any]:
    config = {"configurable": {"thread_id": conversation_id}}
    return asyncio.run(orchestrator._graph.aget_state(config)).values


def tool_results(orchestrator: LangGraphOrchestrator, conversation_id: str) -> list[dict]:
    messages = state_of(orchestrator, conversation_id)["messages"]
    return [json.loads(m.content) for m in messages if isinstance(m, ToolMessage)]


def test_success_verifies_and_streams_tool_events(customers: CustomerData) -> None:
    llm = ToolCallingModel(
        responses=[verify_call(EMAIL, PHONE), make_message("Thanks Priya, you're verified.")]
    )
    orchestrator = make_orchestrator(llm, customers)

    async def collect() -> list[AgentEvent]:
        return [event async for event in orchestrator.stream("I want a refund", "c1")]

    events = asyncio.run(collect())

    tool_events = [e for e in events if isinstance(e, ToolStartEvent | ToolEndEvent)]
    assert tool_events[0] == ToolStartEvent(
        id="call-1", name="verify_identity", args={"email": EMAIL, "phone_last4": PHONE}
    )
    end = tool_events[1]
    assert isinstance(end, ToolEndEvent)
    assert (end.id, end.name, end.ok, end.summary) == (
        "call-1",
        "verify_identity",
        True,
        "Identity verified",
    )
    assert end.duration_ms >= 0
    tokens = "".join(e.text for e in events if isinstance(e, TokenEvent))
    assert tokens == "Let me check those details.\n\nThanks Priya, you're verified."

    state = state_of(orchestrator, "c1")
    assert state["verified_customer_id"] == "C-1001"
    assert state.get("failed_verifications", 0) == 0
    assert tool_results(orchestrator, "c1") == [PRIYA]
    # The second model call sees the tool's result; tools are bound one call at a time.
    assert isinstance(llm.requests[1][-1], ToolMessage)
    assert llm.bindings[0] == {"tools": ["verify_identity"], "parallel_tool_calls": False}


def test_wrong_phone_is_not_verified_and_never_says_which_detail(
    customers: CustomerData,
) -> None:
    llm = ToolCallingModel(
        responses=[
            verify_call(EMAIL, "0000"),
            make_message("Those details don't match."),
            verify_call("someone@else.example", PHONE),
            make_message("Those details don't match."),
        ]
    )
    orchestrator = make_orchestrator(llm, customers)

    asyncio.run(orchestrator.run("Refund please", "wrong-phone"))
    asyncio.run(orchestrator.run("Refund please", "wrong-email"))

    state = state_of(orchestrator, "wrong-phone")
    assert state.get("verified_customer_id") is None
    assert state["failed_verifications"] == 1
    # Wrong phone and wrong email give the same answer.
    assert tool_results(orchestrator, "wrong-phone") == [{"verified": False}]
    assert tool_results(orchestrator, "wrong-email") == [{"verified": False}]


def test_locked_after_two_failures_even_with_correct_details(customers: CustomerData) -> None:
    llm = ToolCallingModel(
        responses=[
            verify_call(EMAIL, "0000", "call-1"),
            verify_call(EMAIL, "1111", "call-2"),
            verify_call(EMAIL, PHONE, "call-3"),
            make_message("Let me connect you with a person."),
        ]
    )
    orchestrator = make_orchestrator(llm, customers)

    result = asyncio.run(orchestrator.run("Refund please", "c1"))

    assert result.reply == (
        "Let me check those details.\n\n" * 3 + "Let me connect you with a person."
    )
    assert tool_results(orchestrator, "c1") == [
        {"verified": False},
        {"verified": False, "locked": True},
        {"verified": False, "locked": True},  # correct details, but no longer checked
    ]
    state = state_of(orchestrator, "c1")
    assert state.get("verified_customer_id") is None
    assert state["failed_verifications"] == 2


def test_verification_state_persists_to_the_next_turn(customers: CustomerData) -> None:
    llm = ToolCallingModel(
        responses=[
            # Conversation "failed": one failure per turn still locks on the second turn.
            verify_call(EMAIL, "0000"),
            make_message("Those details don't match."),
            verify_call(EMAIL, "1111"),
            make_message("Let me connect you with a person."),
            # Conversation "verified": verified on the first turn, still on the second.
            verify_call(EMAIL, PHONE),
            make_message("You're verified."),
            make_message("Refunds take 5 business days."),
        ]
    )
    orchestrator = make_orchestrator(llm, customers)

    asyncio.run(orchestrator.run("Refund please", "failed"))
    asyncio.run(orchestrator.run("Try again", "failed"))
    asyncio.run(orchestrator.run("Refund please", "verified"))
    asyncio.run(orchestrator.run("How long does it take?", "verified"))

    assert tool_results(orchestrator, "failed") == [
        {"verified": False},
        {"verified": False, "locked": True},
    ]
    assert state_of(orchestrator, "failed")["failed_verifications"] == 2
    assert state_of(orchestrator, "verified")["verified_customer_id"] == "C-1001"
    # The second turn's model call still sees the verification in the history.
    assert any(
        isinstance(m, ToolMessage) and json.loads(m.content) == PRIYA for m in llm.requests[-1]
    )
