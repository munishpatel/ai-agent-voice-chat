from fastapi import APIRouter
from pydantic import SecretStr

from app.api.deps import SettingsDep, VectorStoreDep
from app.core.config import Settings
from app.schemas.health import HealthResponse, ServicesStatus, ServiceStatus

router = APIRouter(tags=["health"])


def _status(*values: SecretStr | str | None) -> ServiceStatus:
    def is_set(value: SecretStr | str | None) -> bool:
        if isinstance(value, SecretStr):
            value = value.get_secret_value()
        return bool(value and value.strip())

    return "configured" if all(is_set(value) for value in values) else "missing"


def services_status(settings: Settings) -> ServicesStatus:
    """Report which integrations have their settings filled in. Never calls them."""
    return ServicesStatus(
        anthropic=_status(settings.anthropic_api_key),
        qdrant=_status(settings.qdrant_url, settings.qdrant_api_key),
        langfuse=_status(
            settings.langfuse_secret_key,
            settings.langfuse_public_key,
            settings.langfuse_base_url,
        ),
        elevenlabs=_status(settings.elevenlabs_api_key, settings.elevenlabs_voice_id),
    )


@router.get("/health", response_model=HealthResponse)
async def health(settings: SettingsDep, vector_store: VectorStoreDep) -> HealthResponse:
    return HealthResponse(
        model=settings.llm_model,
        services=services_status(settings),
        qdrant=await vector_store.status(),
    )
