from typing import Literal

from pydantic import BaseModel

ServiceStatus = Literal["configured", "missing"]


class ServicesStatus(BaseModel):
    anthropic: ServiceStatus
    qdrant: ServiceStatus
    langfuse: ServiceStatus
    elevenlabs: ServiceStatus


class HealthResponse(BaseModel):
    status: Literal["ok"] = "ok"
    model: str
    services: ServicesStatus
