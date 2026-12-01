from typing import Any

import anthropic
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.config import get_stream_writer
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.types import RunnableConfig

from app.agent.base import AgentError, AgentResult, AgentStep
from app.agent.prompts import REFUSAL_REPLY, SYSTEM_PROMPT, build_user_turn
from app.rag import RetrievedDocument, VectorStore


class AgentState(MessagesState, total=False):
    # `messages` (from MessagesState) holds the conversation, persisted per conversation.
    question: str
    sources: list[dict[str, Any]]
    reply: str


class LangGraphOrchestrator:
    """Multi-step support agent built as a LangGraph graph: retrieve -> generate."""

    def __init__(self, vector_store: VectorStore, llm: BaseChatModel, top_k: int) -> None:
        self._vector_store = vector_store
        self._llm = llm
        self._top_k = top_k
        self._graph = self._build_graph()

    async def run(self, message: str, conversation_id: str) -> AgentResult:
        config: RunnableConfig = {"configurable": {"thread_id": conversation_id}}

        steps = [
            AgentStep(**event)
            async for event in self._graph.astream(
                {"question": message}, config, stream_mode="custom"
            )
        ]
        state = (await self._graph.aget_state(config)).values

        return AgentResult(
            reply=state["reply"],
            sources=[RetrievedDocument(**source) for source in state["sources"]],
            steps=steps,
        )

    def _build_graph(self):
        graph = StateGraph(AgentState)
        graph.add_node("retrieve", self._retrieve)
        graph.add_node("generate", self._generate)
        graph.add_edge(START, "retrieve")
        graph.add_edge("retrieve", "generate")
        graph.add_edge("generate", END)
        return graph.compile(checkpointer=InMemorySaver())

    async def _retrieve(self, state: AgentState) -> AgentState:
        question = state["question"]
        sources = await self._vector_store.search(question, self._top_k)

        get_stream_writer()(
            {
                "name": "retrieve",
                "detail": {"query": question, "document_ids": [s.id for s in sources]},
            }
        )
        return {
            "sources": [source.model_dump() for source in sources],
            "messages": [HumanMessage(build_user_turn(question, sources))],
        }

    async def _generate(self, state: AgentState) -> AgentState:
        try:
            response = await self._llm.ainvoke([SystemMessage(SYSTEM_PROMPT), *state["messages"]])
        except (anthropic.RateLimitError, anthropic.APIConnectionError) as exc:
            raise AgentError(
                "The assistant is busy right now. Please try again shortly.", retryable=True
            ) from exc
        except anthropic.APIStatusError as exc:
            raise AgentError("The assistant couldn't process this request.") from exc

        stop_reason = response.response_metadata.get("stop_reason")
        usage = response.usage_metadata or {}
        get_stream_writer()(
            {
                "name": "generate",
                "detail": {
                    "model": response.response_metadata.get("model_name"),
                    "stop_reason": stop_reason,
                    "input_tokens": usage.get("input_tokens"),
                    "output_tokens": usage.get("output_tokens"),
                },
            }
        )

        if stop_reason == "refusal":
            return {"reply": REFUSAL_REPLY}

        # The full AIMessage (thinking blocks included) is kept so the next turn
        # replays the conversation exactly as Claude produced it.
        return {"reply": response.text, "messages": [response]}
