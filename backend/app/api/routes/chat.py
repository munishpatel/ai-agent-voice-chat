from uuid import uuid4

from fastapi import APIRouter

from app.api.deps import OrchestratorDep
from app.schemas.chat import ChatRequest, ChatResponse

router = APIRouter(prefix="/chat", tags=["chat"])


@router.post("", response_model=ChatResponse)
async def chat(request: ChatRequest, orchestrator: OrchestratorDep) -> ChatResponse:
    conversation_id = request.conversation_id or str(uuid4())
    result = await orchestrator.run(request.message, conversation_id)

    return ChatResponse.from_result(conversation_id, result)
