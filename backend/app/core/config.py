from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

# backend/.env, resolved from this file so it loads whatever directory the app starts from.
ENV_FILE = Path(__file__).resolve().parents[2] / ".env"


class Settings(BaseSettings):
    """Values that differ per environment, or that you tune: secrets, service URLs and a few
    knobs. Fixed values are constants next to the code that uses them."""

    model_config = SettingsConfigDict(env_file=ENV_FILE, extra="ignore")

    cors_origins: list[str] = ["http://localhost:5173"]
    debug: bool = False

    # LLM
    anthropic_api_key: SecretStr | None = None
    llm_model: str = "claude-haiku-5-5"
    llm_effort: Literal["low", "medium", "high", "xhigh", "max"] = "medium"

    # RAG
    qdrant_url: str
    qdrant_api_key: SecretStr
    qdrant_collection: str = "support_knowledge_base"
    retrieval_top_k: int = 4
    # Confidence gate (app/rag/gate.py). 0.0 disables it until calibrated.
    retrieval_min_score: float = 0.0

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
