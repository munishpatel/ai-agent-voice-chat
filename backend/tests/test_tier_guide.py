import asyncio
import json

import pytest
from langchain_core.messages import AIMessage

from app.agent.events import AgentEvent, CitationEvent, ToolEndEvent, ToolStartEvent
from app.rag import QdrantVectorStore, Retriever
from app.tools import CustomerData
from tests.conftest import ToolCallingModel, make_message
from tests.test_retriever import ENTERPRISE_FLAVOURED_QUERIES
from tests.test_subscription import subscription_call
from tests.test_verify_identity import EMAIL, PHONE, make_orchestrator, tool_results, verify_call


def guide_call(topic: str) -> AIMessage:
    return AIMessage(
        content=[],
        tool_calls=[
            {
                "name": "get_tier_guide",
                "args": {"topic": topic},
                "id": "guide-1",
                "type": "tool_call",
            }
        ],
        response_metadata={"model_name": "claude-haiku-5-5", "stop_reason": "tool_use"},
    )


def tool_citations(events: list[AgentEvent], tool: str) -> list[CitationEvent]:
    """Citation events sent while `tool` ran (between its tool_start and tool_end)."""
    citations, inside = [], False
    for event in events:
        if isinstance(event, ToolStartEvent | ToolEndEvent) and event.name == tool:
            inside = isinstance(event, ToolStartEvent)
        elif inside and isinstance(event, CitationEvent):
            citations.append(event)
    return citations


@pytest.mark.parametrize("topic", ENTERPRISE_FLAVOURED_QUERIES)
def test_pro_tier_never_gets_the_enterprise_guide(
    customers: CustomerData, kb_store: QdrantVectorStore, topic: str
) -> None:
    # The real knowledge base, where an unfiltered search for `topic` ranks the Enterprise
    # guide in the top 4 (see test_retriever.py).
    llm = ToolCallingModel(
        responses=[
            verify_call(EMAIL, PHONE),  # Priya Nair, Pro
            subscription_call(),
            guide_call(topic),
            make_message("Here's how to do that on Pro."),
        ]
    )
    orchestrator = make_orchestrator(llm, customers, Retriever(kb_store, default_k=4))

    async def collect() -> list[AgentEvent]:
        return [event async for event in orchestrator.stream("Help me get set up", "c1")]

    events = asyncio.run(collect())

    guide = tool_results(orchestrator, "c1")[2]
    assert guide["tier"] == "pro"
    assert guide["excerpts"]
    assert {excerpt["doc_id"] for excerpt in guide["excerpts"]} == {"guide-pro"}
    assert all(excerpt["section"] and excerpt["content"] for excerpt in guide["excerpts"])
    # Its excerpts are sent as citation events and kept with the reply.
    citations = tool_citations(events, "get_tier_guide")
    assert [(c.doc_id, c.section) for c in citations] == [
        (excerpt["doc_id"], excerpt["section"]) for excerpt in guide["excerpts"]
    ]
    [reply] = [m for m in asyncio.run(orchestrator.history("c1")) if m.role == "assistant"]
    assert {(c.doc_id, c.section) for c in citations} <= {
        (c.doc_id, c.section) for c in reply.citations
    }


def test_unknown_tier_asks_for_the_subscription_first(
    customers: CustomerData, kb_store: QdrantVectorStore
) -> None:
    llm = ToolCallingModel(
        responses=[
            verify_call(EMAIL, PHONE),
            guide_call("inviting my team"),  # before get_subscription: tier unknown
            make_message("Let me look up your plan first."),
        ]
    )
    orchestrator = make_orchestrator(llm, customers, Retriever(kb_store, default_k=4))

    asyncio.run(orchestrator.run("How do I invite my team?", "c1"))

    guide = tool_results(orchestrator, "c1")[1]
    assert guide["error"] == "tier_unknown"
    assert "get_subscription" in guide["message"]
    assert "excerpts" not in json.dumps(guide)
