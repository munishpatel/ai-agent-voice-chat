"""Events streamed by Orchestrator.stream (SSE protocol in CLAUDE.md).

`event` is the SSE event name; the model's fields are the JSON `data`.
"""

from typing import Any, ClassVar, Literal

from pydantic import BaseModel


class AgentEvent(BaseModel):
    event: ClassVar[str]


class ConversationEvent(AgentEvent):
    event: ClassVar[str] = "conversation"
    conversation_id: str


class StepEvent(AgentEvent):
    event: ClassVar[str] = "step"
    id: str
    name: str
    status: Literal["running", "done", "error"]
    detail: dict[str, Any] | None = None


class CitationEvent(AgentEvent):
    event: ClassVar[str] = "citation"
    doc_id: str | None
    section: str | None
    score: float


class TokenEvent(AgentEvent):
    event: ClassVar[str] = "token"
    text: str


class ErrorEvent(AgentEvent):
    event: ClassVar[str] = "error"
    code: str
    message: str
    retryable: bool


class DoneEvent(AgentEvent):
    event: ClassVar[str] = "done"
    message_id: str
