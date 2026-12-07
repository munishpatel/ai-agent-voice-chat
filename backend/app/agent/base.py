from collections.abc import AsyncGenerator
from typing import Any, Literal, Protocol

from pydantic import BaseModel, Field

from app.agent.events import AgentEvent
from app.rag import RetrievedDocument


class AgentStep(BaseModel):
    """One step of the orchestrator's run, kept for observability."""

    name: str
    detail: dict[str, Any] = Field(default_factory=dict)


class AgentResult(BaseModel):
    reply: str
    sources: list[RetrievedDocument] = Field(default_factory=list)
    steps: list[AgentStep] = Field(default_factory=list)


class Citation(BaseModel):
    doc_id: str | None
    section: str | None
    score: float


class ConversationMessage(BaseModel):
    """One message of a conversation as the user saw it (for restoring the chat)."""

    role: Literal["user", "assistant"]
    text: str
    citations: list[Citation] = Field(default_factory=list)


class AgentError(Exception):
    """Raised when the agent cannot produce a reply."""

    def __init__(self, message: str, *, retryable: bool = False) -> None:
        super().__init__(message)
        self.message = message
        self.retryable = retryable


class Orchestrator(Protocol):
    """Interface every agent implementation must satisfy."""

    async def run(self, message: str, conversation_id: str) -> AgentResult: ...

    async def history(self, conversation_id: str) -> list[ConversationMessage]:
        """The conversation so far, oldest first. Empty for an unknown id."""
        ...

    def stream(self, message: str, conversation_id: str) -> AsyncGenerator[AgentEvent]:
        """Run one turn, yielding events as they happen.

        Yields `conversation` first. Ends with `done`, or with `error` if the turn fails:
        it never raises. Closing the iterator stops the turn, including the LLM call.
        """
        ...
