from typing import Protocol

from pydantic import BaseModel, Field

# Stored as the Qdrant payload, so values must be flat JSON (no nested objects).
MetadataValue = str | int | float | bool | list[str]
Metadata = dict[str, MetadataValue]


class Document(BaseModel):
    id: str
    content: str
    metadata: Metadata = Field(default_factory=dict)


class RetrievedDocument(Document):
    score: float


class VectorStore(Protocol):
    """Interface every vector database adapter must implement."""

    async def add(self, documents: list[Document]) -> None: ...

    async def search(self, query: str, top_k: int) -> list[RetrievedDocument]: ...
