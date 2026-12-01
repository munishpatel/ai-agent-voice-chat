from typing import Any, Protocol

from pydantic import BaseModel, Field

from app.rag import RetrievedDocument


class AgentStep(BaseModel):
    """One step of the orchestrator's run, kept for observability."""

    name: str
    detail: dict[str, Any] = Field(default_factory=dict)


class AgentResult(BaseModel):
    reply: str
    sources: list[RetrievedDocument] = Field(default_factory=list)
    steps: list[AgentStep] = Field(default_factory=list)


class AgentError(Exception):
    """Raised when the agent cannot produce a reply."""

    def __init__(self, message: str, *, retryable: bool = False) -> None:
        super().__init__(message)
        self.message = message
        self.retryable = retryable


class Orchestrator(Protocol):
    """Interface every agent implementation must satisfy."""

    async def run(self, message: str, conversation_id: str) -> AgentResult: ...
