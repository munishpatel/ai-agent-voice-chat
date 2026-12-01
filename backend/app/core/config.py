from functools import lru_cache
from typing import Literal

from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    app_name: str = "Support System API"
    api_prefix: str = "/api"
    cors_origins: list[str] = ["http://localhost:5173"]

    # LLM
    anthropic_api_key: SecretStr | None = None
    llm_model: str = "claude-opus-5-5"
    llm_effort: Literal["low", "medium", "high", "xhigh", "max"] = "medium"
    llm_max_tokens: int = 16000

    # RAG
    qdrant_url: str
    qdrant_api_key: SecretStr
    qdrant_collection: str = "support_knowledge_base"
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    retrieval_top_k: int = 4


@lru_cache
def get_settings() -> Settings:
    return Settings()
