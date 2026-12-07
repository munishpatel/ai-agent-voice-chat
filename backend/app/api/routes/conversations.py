from fastapi import APIRouter

from app.agent import ConversationMessage
from app.api.deps import OrchestratorDep

router = APIRouter(prefix="/conversations", tags=["conversations"])


@router.get("/{conversation_id}", response_model=list[ConversationMessage])
async def get_conversation(
    conversation_id: str, orchestrator: OrchestratorDep
) -> list[ConversationMessage]:
    """The stored conversation, oldest first; an empty list for an unknown id."""
    return await orchestrator.history(conversation_id)
