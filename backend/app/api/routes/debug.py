from typing import Annotated

from fastapi import APIRouter, Query

from app.api.deps import RetrieverDep
from app.rag import Tier
from app.schemas.debug import DebugSearchResponse

# Mounted only when settings.debug is true (see app/main.py).
router = APIRouter(prefix="/debug", tags=["debug"])


@router.get("/search", response_model=DebugSearchResponse)
async def debug_search(
    q: Annotated[str, Query(min_length=1, max_length=1000)],
    tier: Tier,
    retriever: RetrieverDep,
) -> DebugSearchResponse:
    return DebugSearchResponse(
        query=q,
        tier=tier,
        results=await retriever.retrieve(q),
        tier_guides=await retriever.retrieve_tier_guide(q, tier),
    )
