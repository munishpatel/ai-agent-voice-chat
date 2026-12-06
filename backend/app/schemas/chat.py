from typing import Any

from pydantic import BaseModel, Field

from app.agent import AgentResult
from app.rag import Metadata


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=4000)
    conversation_id: str | None = None


class Source(BaseModel):
    """A knowledge-base article the reply was grounded on."""

    id: str
    doc_id: str | None
    section: str | None
    content: str
    score: float
    metadata: Metadata


class Step(BaseModel):
    """One step of the agent's run, for the Observability page."""

    name: str
    detail: dict[str, Any]


class ChatResponse(BaseModel):
    conversation_id: str
    reply: str
    sources: list[Source]
    steps: list[Step]

    @classmethod
    def from_result(cls, conversation_id: str, result: AgentResult) -> "ChatResponse":
        return cls(
            conversation_id=conversation_id,
            reply=result.reply,
            sources=[Source.model_validate(s, from_attributes=True) for s in result.sources],
            steps=[Step.model_validate(s, from_attributes=True) for s in result.steps],
        )
