from typing import Protocol

from pydantic import BaseModel, Field

# Stored as the Qdrant payload, so values must be flat JSON: scalars or lists of scalars.
MetadataScalar = str | int | float | bool
MetadataValue = MetadataScalar | list[MetadataScalar]
Metadata = dict[str, MetadataValue]


class Document(BaseModel):
    id: str
    content: str
    metadata: Metadata = Field(default_factory=dict)


class RetrievedDocument(Document):
    score: float


class VectorStoreStatus(BaseModel):
    """Live state of the vector database. None means unknown or not applicable."""

    reachable: bool
    collection_exists: bool | None = None
    points_count: int | None = None


class VectorStore(Protocol):
    """Interface every vector database adapter must implement."""

    async def add(self, documents: list[Document]) -> None: ...

    async def search(self, query: str, top_k: int) -> list[RetrievedDocument]: ...

    async def status(self) -> VectorStoreStatus:
        """Report the live state, read-only. Must return quickly and never raise."""
        ...
