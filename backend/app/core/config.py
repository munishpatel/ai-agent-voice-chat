from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

# backend/.env, resolved from this file so it loads whatever directory the app starts from.
ENV_FILE = Path(__file__).resolve().parents[2] / ".env"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=ENV_FILE, extra="ignore")

    app_name: str = "Support System API"
    api_prefix: str = "/api"
    cors_origins: list[str] = ["http://localhost:5173"]
    debug: bool = False

    # LLM
    anthropic_api_key: SecretStr | None = None
    llm_model: str = "claude-haiku-5-5"
    llm_effort: Literal["low", "medium", "high", "xhigh", "max"] = "medium"
    llm_max_tokens: int = 16000
    # Turns of conversation history sent to the model (the current one included).
    history_max_turns: int = Field(default=10, ge=1)
    # Query rewrite (graph node rewrite_query): give up after this many seconds and search
    # with the customer's message as is.
    query_rewrite_timeout_seconds: float = Field(default=3.0, gt=0)

    # RAG
    qdrant_url: str
    qdrant_api_key: SecretStr
    qdrant_collection: str = "support_knowledge_base"
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    retrieval_top_k: int = 4
    # Confidence gate (app/rag/gate.py). 0.0 disables each check until calibrated.
    retrieval_min_score: float = 0.0
    retrieval_min_margin: float = Field(default=0.0, ge=0.0)
    retrieval_margin_band: float = Field(default=0.0, ge=0.0)

    # Observability
    langfuse_secret_key: SecretStr | None = None
    langfuse_public_key: SecretStr | None = None
    langfuse_base_url: str = "https://cloud.langfuse.com"

    # Voice
    elevenlabs_api_key: SecretStr | None = None
    elevenlabs_voice_id: str | None = None


@lru_cache
def get_settings() -> Settings:
    return Settings()
