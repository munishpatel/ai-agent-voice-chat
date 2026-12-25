from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.agent import AgentError, LangGraphOrchestrator, build_chat_model, build_rewrite_model
from app.api.router import api_router
from app.api.routes import debug
from app.core.config import Settings, get_settings
from app.rag import ConfidenceGate, QdrantVectorStore, Retriever, build_qdrant_client
from app.tools import CustomerData, build_tools

APP_NAME = "Support System API"
API_PREFIX = "/api"


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or get_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        qdrant = build_qdrant_client(settings)
        vector_store = QdrantVectorStore(qdrant, settings.qdrant_collection)
        await vector_store.ensure_collection()
        await vector_store.ensure_payload_indexes()

        app.state.vector_store = vector_store
        app.state.retriever = Retriever(vector_store, default_k=settings.retrieval_top_k)
        customers = await CustomerData.load()
        app.state.orchestrator = LangGraphOrchestrator(
            app.state.retriever,
            ConfidenceGate.from_settings(settings),
            build_chat_model(settings),
            rewriter=build_rewrite_model(settings),
            tools=build_tools(customers, app.state.retriever),
        )
        yield

        await qdrant.close()

    app = FastAPI(title=APP_NAME, lifespan=lifespan)
    app.state.settings = settings
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    app.include_router(api_router, prefix=API_PREFIX)
    if settings.debug:
        app.include_router(debug.router, prefix=API_PREFIX)

    @app.exception_handler(AgentError)
    async def handle_agent_error(_: Request, exc: AgentError) -> JSONResponse:
        status_code = (
            status.HTTP_503_SERVICE_UNAVAILABLE if exc.retryable else status.HTTP_502_BAD_GATEWAY
        )
        return JSONResponse(status_code=status_code, content={"detail": exc.message})

    return app
