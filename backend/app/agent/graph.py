import asyncio
import logging
import re
from collections.abc import AsyncGenerator
from typing import Any, Literal
from uuid import uuid4

import anthropic
import anyio
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.config import get_stream_writer
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.types import RunnableConfig

from app.agent.base import AgentError, AgentResult, AgentStep
from app.agent.events import (
    AgentEvent,
    CitationEvent,
    ConversationEvent,
    DoneEvent,
    ErrorEvent,
    StepEvent,
    TokenEvent,
)
from app.agent.prompts import FALLBACK_REPLY, REFUSAL_REPLY, SYSTEM_PROMPT, build_user_turn
from app.rag import ConfidenceGate, RetrievedDocument, Retriever

logger = logging.getLogger(__name__)


class AgentState(MessagesState, total=False):
    # `messages` (from MessagesState) holds the conversation, persisted per conversation.
    question: str
    sources: list[dict[str, Any]]
    decision: Literal["answer", "low_confidence"]
    reply: str


def _step(name: str, status: str, detail: dict[str, Any] | None = None) -> None:
    get_stream_writer()({"kind": "step", "name": name, "status": status, "detail": detail})


def _tokens(text: str) -> None:
    """Emit a fixed reply as token events, word by word, like a streamed one."""
    writer = get_stream_writer()
    for piece in re.findall(r"\s*\S+\s*", text):
        writer({"kind": "token", "text": piece})


def _without_empty_text(message: AIMessage) -> AIMessage:
    """Drop empty text from a reply before it is kept in the history.

    When a streamed reply is aggregated, LangChain merges Claude's empty message_start
    chunk ("") into the content blocks. Sent back on the next turn, it becomes an empty
    text block, which the API rejects with a 400. It was never part of Claude's reply, so
    removing it doesn't edit the history; thinking blocks are kept untouched.
    """
    if not isinstance(message.content, list):
        return message
    content = [
        block
        for block in message.content
        if block != ""
        and not (isinstance(block, dict) and block.get("type") == "text" and not block.get("text"))
    ]
    return message.model_copy(update={"content": content})


class LangGraphOrchestrator:
    """Support agent built as a LangGraph graph.

    retrieve -> gate -> generate, or retrieve -> gate -> fallback when retrieval is low
    confidence. The fallback replies with a fixed message and never calls the LLM.

    Nodes report progress through LangGraph's custom stream ({"kind": "step" | "citation" |
    "token", ...}); run() keeps the finished steps, stream() turns everything into events.
    """

    def __init__(self, retriever: Retriever, gate: ConfidenceGate, llm: BaseChatModel) -> None:
        self._retriever = retriever
        self._gate = gate
        self._llm = llm
        self._graph = self._build_graph()

    async def run(self, message: str, conversation_id: str) -> AgentResult:
        config = self._config(conversation_id)

        steps = [
            AgentStep(name=event["name"], detail=event["detail"] or {})
            async for event in self._graph.astream(
                {"question": message}, config, stream_mode="custom"
            )
            if event["kind"] == "step" and event["status"] == "done"
        ]
        state = (await self._graph.aget_state(config)).values

        return AgentResult(
            reply=state["reply"],
            sources=[RetrievedDocument(**source) for source in state["sources"]],
            steps=steps,
        )

    async def stream(self, message: str, conversation_id: str) -> AsyncGenerator[AgentEvent]:
        yield ConversationEvent(conversation_id=conversation_id)

        # The graph runs in its own task, so the caller's cancellation never lands inside
        # LangGraph: an anyio cancel scope (Starlette on client disconnect) re-cancels every
        # await, which breaks LangGraph's cleanup and leaves the LLM call running. A single
        # task.cancel() stops it cleanly.
        queue: asyncio.Queue[AgentEvent | None] = asyncio.Queue()
        task = asyncio.create_task(self._produce(message, conversation_id, queue))
        try:
            while (event := await queue.get()) is not None:
                yield event
        finally:
            task.cancel()
            with anyio.CancelScope(shield=True):
                await asyncio.gather(task, return_exceptions=True)

    async def _produce(
        self, message: str, conversation_id: str, queue: asyncio.Queue[AgentEvent | None]
    ) -> None:
        """Run the graph, putting its events on `queue`, then None when finished."""
        try:
            async for mode, payload in self._graph.astream(
                {"question": message},
                self._config(conversation_id),
                stream_mode=["custom", "messages"],
            ):
                event = self._to_event(mode, payload)
                if event is not None:
                    queue.put_nowait(event)
            queue.put_nowait(DoneEvent(message_id=str(uuid4())))
        except AgentError as exc:
            queue.put_nowait(
                ErrorEvent(code="agent_error", message=exc.message, retryable=exc.retryable)
            )
        except Exception:
            logger.exception("Streaming turn failed")
            queue.put_nowait(
                ErrorEvent(
                    code="internal_error",
                    message="Something went wrong. Please try again.",
                    retryable=False,
                )
            )
        finally:
            queue.put_nowait(None)

    @staticmethod
    def _to_event(mode: str, payload: Any) -> AgentEvent | None:
        if mode == "messages":
            chunk, metadata = payload
            # Only Claude's reply: the messages stream also replays messages that other
            # nodes write to the state (the user turn, the fallback reply).
            is_reply = metadata.get("langgraph_node") == "generate"
            if is_reply and isinstance(chunk, AIMessage) and chunk.text:
                return TokenEvent(text=chunk.text)
            return None

        kind = payload["kind"]
        if kind == "step":
            name = payload["name"]
            return StepEvent(id=name, name=name, status=payload["status"], detail=payload["detail"])
        if kind == "citation":
            return CitationEvent(**payload["citation"])
        if kind == "token":
            return TokenEvent(text=payload["text"])
        return None

    @staticmethod
    def _config(conversation_id: str) -> RunnableConfig:
        return {"configurable": {"thread_id": conversation_id}}

    def _build_graph(self):
        graph = StateGraph(AgentState)
        graph.add_node("retrieve", self._retrieve)
        graph.add_node("gate", self._assess)
        graph.add_node("generate", self._generate)
        graph.add_node("fallback", self._fallback)
        graph.add_edge(START, "retrieve")
        graph.add_edge("retrieve", "gate")
        graph.add_conditional_edges(
            "gate",
            lambda state: state["decision"],
            {"answer": "generate", "low_confidence": "fallback"},
        )
        graph.add_edge("generate", END)
        graph.add_edge("fallback", END)
        return graph.compile(checkpointer=InMemorySaver())

    async def _retrieve(self, state: AgentState) -> AgentState:
        question = state["question"]
        _step("retrieve", "running")
        sources = await self._retriever.retrieve(question)

        _step("retrieve", "done", {"query": question, "document_ids": [s.id for s in sources]})
        return {
            "sources": [source.model_dump() for source in sources],
            "messages": [HumanMessage(build_user_turn(question, sources))],
        }

    async def _assess(self, state: AgentState) -> AgentState:
        sources = [RetrievedDocument(**s) for s in state["sources"]]
        result = self._gate.assess(sources)

        _step("gate", "done", result.model_dump())
        if result.decision == "answer":
            writer = get_stream_writer()
            for source in sources:
                citation = {"doc_id": source.doc_id, "section": source.section}
                writer({"kind": "citation", "citation": {**citation, "score": source.score}})
        return {"decision": result.decision}

    async def _fallback(self, state: AgentState) -> AgentState:
        _tokens(FALLBACK_REPLY)
        _step("fallback", "done", {})
        # The reply isn't grounded on the retrieved chunks, so none are returned as sources.
        # It is kept in the history so the next turn sees what the customer was told.
        return {"reply": FALLBACK_REPLY, "sources": [], "messages": [AIMessage(FALLBACK_REPLY)]}

    async def _generate(self, state: AgentState) -> AgentState:
        messages: list[BaseMessage] = [SystemMessage(SYSTEM_PROMPT), *state["messages"]]
        try:
            response = await self._llm.ainvoke(messages)
        except (anthropic.RateLimitError, anthropic.APIConnectionError) as exc:
            raise AgentError(
                "The assistant is busy right now. Please try again shortly.", retryable=True
            ) from exc
        except anthropic.APIStatusError as exc:
            # The API's error body says what was wrong; it never contains the API key.
            logger.warning("Claude API error %s: %s", exc.status_code, exc.message)
            raise AgentError("The assistant couldn't process this request.") from exc

        stop_reason = response.response_metadata.get("stop_reason")
        usage = response.usage_metadata or {}
        _step(
            "generate",
            "done",
            {
                "model": response.response_metadata.get("model_name"),
                "stop_reason": stop_reason,
                "input_tokens": usage.get("input_tokens"),
                "output_tokens": usage.get("output_tokens"),
            },
        )

        if stop_reason == "refusal":
            _tokens(REFUSAL_REPLY)
            return {"reply": REFUSAL_REPLY}

        # The full AIMessage (thinking blocks included) is kept so the next turn
        # replays the conversation exactly as Claude produced it.
        return {"reply": response.text, "messages": [_without_empty_text(response)]}
