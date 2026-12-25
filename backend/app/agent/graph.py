import asyncio
import logging
import operator
import re
import time
from collections.abc import AsyncGenerator, Awaitable, Callable, Sequence
from typing import Annotated, Any, Literal, TypedDict
from uuid import uuid4

import anthropic
import anyio
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)
from langchain_core.tools import BaseTool
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.config import get_stream_writer
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode
from langgraph.prebuilt.tool_node import ToolCallRequest
from langgraph.types import Command, RunnableConfig

from app.agent.base import AgentError, AgentResult, AgentStep, ConversationMessage
from app.agent.events import (
    AgentEvent,
    CitationEvent,
    ConversationEvent,
    DoneEvent,
    ErrorEvent,
    StepEvent,
    TokenEvent,
    ToolEndEvent,
    ToolStartEvent,
)
from app.agent.llm import REWRITE_TIMEOUT_SECONDS
from app.agent.prompts import (
    REFUSAL_REPLY,
    REWRITE_PROMPT,
    SYSTEM_PROMPT,
    build_rewrite_input,
    build_user_turn,
)
from app.rag import ConfidenceGate, RetrievedDocument, Retriever, Tier

logger = logging.getLogger(__name__)


Mode = Literal["chat", "voice"]

# Turns of conversation history sent to the model, the current one included. The full
# history stays in the state (for GET /api/conversations/{id}).
HISTORY_MAX_TURNS = 10

# Model calls per turn in the agent <-> tools loop. The last one may not call tools, so a
# turn always ends with a reply (and no tool call is left without its result).
MAX_AGENT_ITERATIONS = 6


class AgentState(TypedDict, total=False):
    """Everything the graph keeps for one conversation (thread_id = conversation_id).

    Saved by the checkpointer after every node, so all of it carries over to the next turn.
    Keys a turn hasn't set yet are absent: read them with .get() and the defaults below.
    """

    # The conversation as the model sees it: each user turn includes the policy excerpts
    # retrieved for it; tool calls and their results are kept too.
    messages: Annotated[list[BaseMessage], add_messages]
    conversation_id: str
    mode: Mode  # the channel of the current turn
    # Chunks retrieved for the current turn (RetrievedDocument dicts).
    retrieved: list[dict[str, Any]]
    # The confidence gate's result for the current turn (GateResult dict).
    gate: dict[str, Any]
    # Facts about the customer, for the whole conversation. The verify_identity tool sets
    # verified_customer_id and failed_verifications, get_subscription sets tier; nothing
    # sets escalation yet.
    verified_customer_id: str | None  # default None: not verified
    tier: Tier | None  # default None: unknown
    failed_verifications: int  # default 0
    escalation: dict[str, Any] | None  # default None: not handed to a person

    # Working values of the current turn.
    question: str  # the customer's message, as they wrote or said it
    # The question used for retrieval and the confidence gate: the customer's message,
    # rewritten into a standalone question on follow-ups (node rewrite_query).
    rewritten_query: str
    reply: str
    # The conversation as the user saw it (ConversationMessage dicts), for restoring the
    # chat. Nodes append to it.
    transcript: Annotated[list[dict[str, Any]], operator.add]


def _step(
    name: str, status: str, detail: dict[str, Any] | None = None, label: str | None = None
) -> None:
    """Report a step. `label` is the text shown to the user (defaults to `name`)."""
    get_stream_writer()(
        {"kind": "step", "name": name, "label": label, "status": status, "detail": detail}
    )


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


def _turn_replies(messages: list[BaseMessage]) -> list[AIMessage]:
    """The model's replies in the current turn (after the last user message), in order."""
    replies: list[AIMessage] = []
    for message in reversed(messages):
        if isinstance(message, HumanMessage):
            break
        if isinstance(message, AIMessage):
            replies.append(message)
    return replies[::-1]


def _tool_citations(messages: list[BaseMessage]) -> list[dict[str, Any]]:
    """Citations from the current turn's tool results (e.g. get_tier_guide's excerpts)."""
    citations: list[dict[str, Any]] = []
    for message in reversed(messages):
        if isinstance(message, HumanMessage):
            break
        if isinstance(message, ToolMessage) and isinstance(message.artifact, dict):
            citations[:0] = message.artifact.get("citations", [])
    return citations


def _agent_iterations(messages: list[BaseMessage]) -> int:
    """Model calls made so far in the current turn."""
    return len(_turn_replies(messages))


# Between the texts of the model calls of one turn (e.g. "Let me check that." before a
# tool call and the answer after it), in the stream and in the reply.
REPLY_SEPARATOR = "\n\n"


def _tool_result(result: ToolMessage | Command) -> ToolMessage | None:
    """The ToolMessage a tool produced, directly or in its Command's update."""
    if isinstance(result, ToolMessage):
        return result
    update = result.update if isinstance(result.update, dict) else {}
    return next((m for m in update.get("messages", []) if isinstance(m, ToolMessage)), None)


def _last_turns(messages: list[BaseMessage], turns: int) -> list[BaseMessage]:
    """The last `turns` turns (the current one included); a turn starts at a user message."""
    starts = [i for i, message in enumerate(messages) if isinstance(message, HumanMessage)]
    return messages[starts[-turns] :] if len(starts) > turns else messages


# Conversation turns the rewrite step sees, besides the new message.
REWRITE_CONTEXT_TURNS = 4
REWRITE_STEP_LABEL = "Understanding your question"


def _recent_turns(transcript: list[dict[str, Any]], turns: int) -> list[tuple[str, str]]:
    """(role, text) of the last `turns` turns; a turn starts at a user message."""
    starts = [i for i, entry in enumerate(transcript) if entry["role"] == "user"]
    recent = transcript[starts[-turns] :] if len(starts) > turns else transcript
    return [(entry["role"], entry["text"]) for entry in recent]


def _said(role: str, text: str, citations: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    return ConversationMessage(role=role, text=text, citations=citations or []).model_dump()


class LangGraphOrchestrator:
    """Support agent built as a LangGraph graph.

    rewrite_query -> retrieve -> confidence_gate -> agent. The agent loops through the
    tools node while the model calls tools, at most MAX_AGENT_ITERATIONS model calls per
    turn.

    The confidence gate decides what the agent may answer from, not whether it runs: when
    retrieval is low confidence the agent gets no policy excerpts (and no citations), so it
    can't state policy facts, but it can still greet, ask for details and call tools.

    rewrite_query turns a follow-up ("and for monthly plans?") into a standalone question
    for retrieval and the gate; the answer step still gets the customer's own words. It
    reads only the graph state, so every channel (HTTP, SSE, voice) goes through it.

    Nodes report progress through LangGraph's custom stream ({"kind": "step" | "citation" |
    "token", ...}); run() keeps the finished steps, stream() turns everything into events.
    """

    def __init__(
        self,
        retriever: Retriever,
        gate: ConfidenceGate,
        llm: BaseChatModel,
        history_turns: int = HISTORY_MAX_TURNS,
        rewriter: BaseChatModel | None = None,
        rewrite_timeout: float = REWRITE_TIMEOUT_SECONDS,
        tools: Sequence[BaseTool] = (),
    ) -> None:
        self._retriever = retriever
        self._gate = gate
        self._llm = llm
        self._tools = list(tools)
        self._history_turns = history_turns
        # Without a rewriter, retrieval always uses the customer's message as is.
        self._rewriter = rewriter
        self._rewrite_timeout = rewrite_timeout
        self._graph = self._build_graph()

    async def run(self, message: str, conversation_id: str) -> AgentResult:
        config = self._config(conversation_id)

        steps = [
            AgentStep(name=event["name"], detail=event["detail"] or {})
            async for event in self._graph.astream(
                self._turn_input(message, conversation_id), config, stream_mode="custom"
            )
            if event["kind"] == "step" and event["status"] == "done"
        ]
        state = (await self._graph.aget_state(config)).values

        # On low confidence the agent never saw the retrieved chunks, so none are sources.
        grounded = state["gate"]["decision"] == "answer"
        return AgentResult(
            reply=state["reply"],
            sources=[RetrievedDocument(**s) for s in state["retrieved"]] if grounded else [],
            steps=steps,
        )

    async def history(self, conversation_id: str) -> list[ConversationMessage]:
        state = await self._graph.aget_state(self._config(conversation_id))
        return [ConversationMessage(**entry) for entry in state.values.get("transcript", [])]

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
                self._turn_input(message, conversation_id),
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
            # nodes write to the state (the user turn).
            is_reply = metadata.get("langgraph_node") == "agent"
            if is_reply and isinstance(chunk, AIMessage) and chunk.text:
                return TokenEvent(text=chunk.text)
            return None

        kind = payload["kind"]
        if kind == "step":
            name = payload["name"]
            return StepEvent(
                id=name,
                name=payload["label"] or name,
                status=payload["status"],
                detail=payload["detail"],
            )
        if kind == "tool_start":
            return ToolStartEvent(**payload["event"])
        if kind == "tool_end":
            return ToolEndEvent(**payload["event"])
        if kind == "citation":
            return CitationEvent(**payload["citation"])
        if kind == "token":
            return TokenEvent(text=payload["text"])
        return None

    @staticmethod
    def _turn_input(message: str, conversation_id: str, mode: Mode = "chat") -> AgentState:
        # Only this turn's values: the conversation's facts come from the checkpointer.
        return {"question": message, "conversation_id": conversation_id, "mode": mode}

    @staticmethod
    def _config(conversation_id: str) -> RunnableConfig:
        return {"configurable": {"thread_id": conversation_id}}

    def _build_graph(self):
        graph = StateGraph(AgentState)
        graph.add_node("rewrite_query", self._rewrite_query)
        graph.add_node("retrieve", self._retrieve)
        # Not named "gate": a node can't share its name with a state key.
        graph.add_node("confidence_gate", self._assess)
        graph.add_node("agent", self._agent)
        graph.add_node("tools", ToolNode(self._tools, awrap_tool_call=self._run_tool))
        graph.add_edge(START, "rewrite_query")
        graph.add_edge("rewrite_query", "retrieve")
        graph.add_edge("retrieve", "confidence_gate")
        graph.add_edge("confidence_gate", "agent")
        graph.add_conditional_edges("agent", self._after_agent, ["tools", END])
        graph.add_edge("tools", "agent")
        # Conversations live in this in-memory saver, keyed by thread_id = conversation_id.
        # It is per process: history is lost when the server restarts, and it only works
        # with a single instance (another replica wouldn't see it). Use a persistent,
        # shared checkpointer (e.g. Postgres) to change either.
        return graph.compile(checkpointer=InMemorySaver())

    async def _rewrite_query(self, state: AgentState) -> AgentState:
        question = state["question"]
        # The transcript holds earlier turns only: this turn is added by retrieve.
        earlier = state.get("transcript", [])
        if self._rewriter is None or not any(entry["role"] == "user" for entry in earlier):
            return {"rewritten_query": question}  # first turn: nothing to resolve

        _step("rewrite_query", "running", label=REWRITE_STEP_LABEL)
        rewritten, fallback = await self._rewrite(
            self._rewriter, _recent_turns(earlier, REWRITE_CONTEXT_TURNS), question
        )
        detail: dict[str, Any] = {"rewritten_query": rewritten, "changed": rewritten != question}
        if fallback:
            detail["fallback"] = fallback
        _step("rewrite_query", "done", detail, label=REWRITE_STEP_LABEL)
        return {"rewritten_query": rewritten}

    async def _rewrite(
        self, rewriter: BaseChatModel, turns: list[tuple[str, str]], question: str
    ) -> tuple[str, str | None]:
        """The standalone question, and why the original was kept instead (None if it wasn't).

        Never raises (cancellation aside): on any failure retrieval uses `question` as is.
        """
        messages = [
            SystemMessage(REWRITE_PROMPT),
            HumanMessage(build_rewrite_input(turns, question)),
        ]
        try:
            async with asyncio.timeout(self._rewrite_timeout):
                response = await rewriter.ainvoke(messages)
        except TimeoutError:
            logger.warning("Query rewrite timed out after %ss", self._rewrite_timeout)
            return question, "timeout"
        except Exception as exc:
            logger.warning("Query rewrite failed (%s): %s", type(exc).__name__, exc)
            return question, "error"

        rewritten = response.text.strip()
        stop_reason = response.response_metadata.get("stop_reason", "end_turn")
        if not rewritten or stop_reason != "end_turn":
            # Empty, cut off at max_tokens, or a refusal: not a usable question.
            logger.warning("Query rewrite unusable (stop_reason=%s)", stop_reason)
            return question, "unusable"
        return rewritten, None

    async def _retrieve(self, state: AgentState) -> AgentState:
        question = state["question"]
        query = state.get("rewritten_query") or question
        _step("retrieve", "running")
        sources = await self._retriever.retrieve(query)

        _step("retrieve", "done", {"query": query, "document_ids": [s.id for s in sources]})
        return {
            "retrieved": [source.model_dump() for source in sources],
            "transcript": [_said("user", question)],
        }

    async def _assess(self, state: AgentState) -> AgentState:
        sources = [RetrievedDocument(**s) for s in state["retrieved"]]
        result = self._gate.assess(sources)

        _step("gate", "done", result.model_dump())
        grounded = result.decision == "answer"
        if grounded:
            writer = get_stream_writer()
            for source in sources:
                citation = {"doc_id": source.doc_id, "section": source.section}
                writer({"kind": "citation", "citation": {**citation, "score": source.score}})
        # Low confidence: the customer's message goes to the agent without the excerpts.
        excerpts = sources if grounded else []
        return {
            "gate": result.model_dump(),
            "messages": [HumanMessage(build_user_turn(state["question"], excerpts))],
        }

    def _after_agent(self, state: AgentState) -> str:
        """To the tools node if the model called tools, else the turn is over."""
        last = state["messages"][-1]
        wants_tools = isinstance(last, AIMessage) and bool(last.tool_calls)
        if wants_tools and _agent_iterations(state["messages"]) < MAX_AGENT_ITERATIONS:
            return "tools"
        return END

    @staticmethod
    async def _run_tool(
        request: ToolCallRequest,
        execute: Callable[[ToolCallRequest], Awaitable[ToolMessage | Command]],
    ) -> ToolMessage | Command:
        """Run one tool call, reporting it as tool_start and tool_end events.

        A tool's ToolMessage artifact may hold a `summary` (for tool_end) and `citations`
        (sent as citation events, like the policy excerpts'); neither goes to the model.
        """
        call = request.tool_call
        call_id, name = call["id"] or "", call["name"]
        writer = get_stream_writer()
        writer({"kind": "tool_start", "event": {"id": call_id, "name": name, "args": call["args"]}})
        started = time.perf_counter()
        ok, summary = False, "Failed"
        try:
            result = await execute(request)
            message = _tool_result(result)
            if message is not None:
                ok = message.status != "error"
                artifact = message.artifact if isinstance(message.artifact, dict) else {}
                summary = str(artifact.get("summary") or message.text[:200])
                for citation in artifact.get("citations", []):
                    writer({"kind": "citation", "citation": citation})
            return result
        finally:
            duration_ms = round((time.perf_counter() - started) * 1000)
            end = {"id": call_id, "name": name, "ok": ok, "summary": summary}
            writer({"kind": "tool_end", "event": {**end, "duration_ms": duration_ms}})

    def _model_for(self, iteration: int) -> Any:
        """The chat model for this model call, with the tools bound if there are any."""
        if not self._tools:
            return self._llm
        if iteration >= MAX_AGENT_ITERATIONS:
            # Last call of the turn: tools stay defined (the history may hold tool calls)
            # but the model must reply in text.
            return self._llm.bind_tools(self._tools, tool_choice={"type": "none"})
        # One tool call at a time: tools update the conversation's state, and two calls in
        # one step (e.g. two verify_identity attempts) would race on it.
        return self._llm.bind_tools(self._tools, parallel_tool_calls=False)

    async def _agent(self, state: AgentState) -> AgentState:
        # Only the last turns go to the model; the full history stays in the state.
        history = _last_turns(state["messages"], self._history_turns)
        messages: list[BaseMessage] = [SystemMessage(SYSTEM_PROMPT), *history]
        earlier = [reply.text for reply in _turn_replies(state["messages"]) if reply.text]
        if earlier:
            # This call's text continues what the customer already saw in this turn.
            get_stream_writer()({"kind": "token", "text": REPLY_SEPARATOR})
        model = self._model_for(len(_turn_replies(state["messages"])) + 1)
        try:
            response = await model.ainvoke(messages)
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
            return {"reply": REFUSAL_REPLY, "transcript": [_said("assistant", REFUSAL_REPLY)]}

        if response.tool_calls:
            # The tools node runs them and the model is called again with their results.
            return {"messages": [_without_empty_text(response)]}

        grounded = state["gate"]["decision"] == "answer"
        citations = [
            {"doc_id": s.doc_id, "section": s.section, "score": s.score}
            for s in (RetrievedDocument(**source) for source in state["retrieved"])
            if grounded
        ] + _tool_citations(state["messages"])
        # Everything the customer saw in this turn, e.g. "Let me check that." + the answer.
        reply = REPLY_SEPARATOR.join([*earlier, response.text] if response.text else earlier)
        # The full AIMessage (thinking blocks included) is kept so the next turn
        # replays the conversation exactly as Claude produced it.
        return {
            "reply": reply,
            "messages": [_without_empty_text(response)],
            "transcript": [_said("assistant", reply, citations)],
        }
