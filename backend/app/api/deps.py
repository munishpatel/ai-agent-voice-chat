from typing import Annotated

from fastapi import Depends, Request

from app.agent import Orchestrator
from app.rag import VectorStore


def get_orchestrator(request: Request) -> Orchestrator:
    return request.app.state.orchestrator


def get_vector_store(request: Request) -> VectorStore:
    return request.app.state.vector_store


OrchestratorDep = Annotated[Orchestrator, Depends(get_orchestrator)]
VectorStoreDep = Annotated[VectorStore, Depends(get_vector_store)]
