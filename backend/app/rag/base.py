from typing import Protocol

from pydantic import BaseModel, Field, computed_field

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

    # Read from the knowledge-base metadata (see brightwave-kb/scripts/chunker.py).
    @computed_field
    @property
    def doc_id(self) -> str | None:
        return self._text("doc_id")

    @computed_field
    @property
    def section(self) -> str | None:
        return self._text("section")

    @computed_field
    @property
    def title(self) -> str | None:
        return self._text("title")

    @computed_field
    @property
    def category(self) -> str | None:
        return self._text("category")

    @computed_field
    @property
    def tiers(self) -> list[str]:
        value = self.metadata.get("tiers")
        return [str(tier) for tier in value] if isinstance(value, list) else []

    def _text(self, key: str) -> str | None:
        value = self.metadata.get(key)
        return value if isinstance(value, str) else None


class SearchFilter(BaseModel):
    """Restricts a search by metadata. Every condition that is set must match."""

    category: str | None = None
    tier: str | None = None


class VectorStoreStatus(BaseModel):
    """Live state of the vector database. None means unknown or not applicable."""

    reachable: bool
    collection_exists: bool | None = None
    points_count: int | None = None


class VectorStore(Protocol):
    """Interface every vector database adapter must implement."""

    async def add(self, documents: list[Document]) -> None: ...

    async def search(
        self, query: str, top_k: int, metadata_filter: SearchFilter | None = None
    ) -> list[RetrievedDocument]:
        """Closest documents first. `metadata_filter.tier` matches if `tiers` contains it."""
        ...

    async def status(self) -> VectorStoreStatus:
        """Report the live state, read-only. Must return quickly and never raise."""
        ...
