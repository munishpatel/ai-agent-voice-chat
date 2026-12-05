from pydantic import BaseModel

from app.rag import RetrievedDocument, Tier


class DebugSearchResponse(BaseModel):
    query: str
    tier: Tier
    results: list[RetrievedDocument]
    """`retrieve(query)`: every document, no tier filter."""
    tier_guides: list[RetrievedDocument]
    """`retrieve_tier_guide(query, tier)`: only the guide for `tier`."""
