from typing import Annotated

from fastapi import Depends, Request

from app.agent import Orchestrator
from app.core.config import Settings
from app.rag import Retriever, VectorStore


def get_app_settings(request: Request) -> Settings:
    return request.app.state.settings


def get_orchestrator(request: Request) -> Orchestrator:
    return request.app.state.orchestrator


def get_vector_store(request: Request) -> VectorStore:
    return request.app.state.vector_store


def get_retriever(request: Request) -> Retriever:
    return request.app.state.retriever


SettingsDep = Annotated[Settings, Depends(get_app_settings)]
OrchestratorDep = Annotated[Orchestrator, Depends(get_orchestrator)]
VectorStoreDep = Annotated[VectorStore, Depends(get_vector_store)]
RetrieverDep = Annotated[Retriever, Depends(get_retriever)]
