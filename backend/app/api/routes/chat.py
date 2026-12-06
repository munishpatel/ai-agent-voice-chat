from collections.abc import AsyncGenerator, AsyncIterator, Awaitable, Callable
from uuid import uuid4

import anyio
from fastapi import APIRouter, Request
from fastapi.responses import StreamingResponse

from app.agent import AgentEvent
from app.api.deps import OrchestratorDep
from app.schemas.chat import ChatRequest, ChatResponse

router = APIRouter(prefix="/chat", tags=["chat"])

SSE_HEADERS = {"Cache-Control": "no-cache", "X-Accel-Buffering": "no"}


@router.post("", response_model=ChatResponse)
async def chat(request: ChatRequest, orchestrator: OrchestratorDep) -> ChatResponse:
    conversation_id = request.conversation_id or str(uuid4())
    result = await orchestrator.run(request.message, conversation_id)

    return ChatResponse.from_result(conversation_id, result)


def format_sse(event: AgentEvent) -> str:
    return f"event: {event.event}\ndata: {event.model_dump_json()}\n\n"


async def sse_events(
    stream: AsyncGenerator[AgentEvent], is_disconnected: Callable[[], Awaitable[bool]]
) -> AsyncIterator[str]:
    """Format the turn's events as SSE, and stop the turn when the client goes away."""
    try:
        async for event in stream:
            if await is_disconnected():
                break
            yield format_sse(event)
    finally:
        # On disconnect Starlette cancels this task, which would also cancel a plain
        # `await` here. Shielded, closing the stream stops the graph and the LLM call.
        with anyio.CancelScope(shield=True):
            await stream.aclose()


@router.post("/stream", response_class=StreamingResponse)
async def chat_stream(
    request: ChatRequest, http_request: Request, orchestrator: OrchestratorDep
) -> StreamingResponse:
    """Stream one turn as Server-Sent Events (protocol in CLAUDE.md)."""
    conversation_id = request.conversation_id or str(uuid4())
    stream = orchestrator.stream(request.message, conversation_id)

    return StreamingResponse(
        sse_events(stream, http_request.is_disconnected),
        media_type="text/event-stream",
        headers=SSE_HEADERS,
    )
