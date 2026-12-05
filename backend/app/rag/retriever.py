from typing import Literal

from app.rag.base import RetrievedDocument, SearchFilter, VectorStore

Tier = Literal["free", "pro", "business", "enterprise"]

GUIDE_CATEGORY = "guide"


class Retriever:
    """Knowledge-base lookups the agent uses, built on the VectorStore seam."""

    def __init__(self, vector_store: VectorStore, default_k: int) -> None:
        self._vector_store = vector_store
        self._default_k = default_k

    async def retrieve(self, query: str, k: int | None = None) -> list[RetrievedDocument]:
        """Search every document, policies included, with no tier filter."""
        return await self._vector_store.search(query, k or self._default_k)

    async def retrieve_tier_guide(
        self, query: str, tier: Tier, k: int = 2
    ) -> list[RetrievedDocument]:
        """Search only the guide written for `tier`."""
        return await self._vector_store.search(
            query, k, SearchFilter(category=GUIDE_CATEGORY, tier=tier)
        )
