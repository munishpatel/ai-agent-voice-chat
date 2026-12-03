import pytest
from fastapi.testclient import TestClient

from app.api.deps import get_app_settings
from app.api.routes.health import services_status
from app.core.config import Settings


def make_settings(**overrides: str) -> Settings:
    values = {"qdrant_url": "http://qdrant.test", "qdrant_api_key": "test-qdrant-key"}
    return Settings(_env_file=None, **{**values, **overrides})


@pytest.fixture(autouse=True)
def clear_service_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in (
        "ANTHROPIC_API_KEY",
        "LANGFUSE_SECRET_KEY",
        "LANGFUSE_PUBLIC_KEY",
        "LANGFUSE_BASE_URL",
        "ELEVENLABS_API_KEY",
        "ELEVENLABS_VOICE_ID",
    ):
        monkeypatch.delenv(name, raising=False)


def test_health_reports_configured_and_missing_services(
    client: TestClient, settings: Settings
) -> None:
    response = client.get("/api/health")

    assert response.status_code == 200
    assert response.json() == {
        "status": "ok",
        "model": settings.llm_model,
        "services": {
            "anthropic": "configured",
            "qdrant": "configured",
            "langfuse": "missing",
            "elevenlabs": "missing",
        },
        "qdrant": {"reachable": True, "collection_exists": True, "points_count": 0},
    }


def test_health_survives_qdrant_failure(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def fail(*_: object, **__: object) -> bool:
        raise ConnectionError("qdrant is down")

    monkeypatch.setattr(client.app.state.vector_store._client, "collection_exists", fail)

    response = client.get("/api/health")

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["services"]["qdrant"] == "configured"
    assert body["qdrant"] == {
        "reachable": False,
        "collection_exists": None,
        "points_count": None,
    }


def test_health_reports_all_services_configured(client: TestClient) -> None:
    settings = make_settings(
        anthropic_api_key="test-key",
        langfuse_secret_key="sk-lf-test",
        langfuse_public_key="pk-lf-test",
        elevenlabs_api_key="el-test",
        elevenlabs_voice_id="voice-123",
    )
    client.app.dependency_overrides[get_app_settings] = lambda: settings

    response = client.get("/api/health")

    assert response.json()["services"] == {
        "anthropic": "configured",
        "qdrant": "configured",
        "langfuse": "configured",
        "elevenlabs": "configured",
    }


def test_health_never_exposes_secret_values(client: TestClient) -> None:
    response = client.get("/api/health")

    assert "test-key" not in response.text
    assert "test-qdrant-key" not in response.text


def test_all_optional_services_missing_by_default() -> None:
    status = services_status(make_settings())

    assert status.anthropic == "missing"
    assert status.qdrant == "configured"
    assert status.langfuse == "missing"
    assert status.elevenlabs == "missing"


@pytest.mark.parametrize(
    ("overrides", "service"),
    [
        ({"anthropic_api_key": "   "}, "anthropic"),
        ({"qdrant_api_key": ""}, "qdrant"),
        ({"qdrant_url": ""}, "qdrant"),
        ({"langfuse_secret_key": "sk", "langfuse_public_key": ""}, "langfuse"),
        ({"langfuse_secret_key": "", "langfuse_public_key": "pk"}, "langfuse"),
        (
            {"langfuse_secret_key": "sk", "langfuse_public_key": "pk", "langfuse_base_url": ""},
            "langfuse",
        ),
        ({"elevenlabs_api_key": "el"}, "elevenlabs"),
        ({"elevenlabs_voice_id": "voice-123"}, "elevenlabs"),
    ],
    ids=[
        "anthropic-blank-key",
        "qdrant-blank-key",
        "qdrant-blank-url",
        "langfuse-no-public-key",
        "langfuse-no-secret-key",
        "langfuse-no-base-url",
        "elevenlabs-no-voice-id",
        "elevenlabs-no-api-key",
    ],
)
def test_service_is_missing_unless_every_setting_is_filled(
    overrides: dict[str, str], service: str
) -> None:
    status = services_status(make_settings(**overrides))

    assert getattr(status, service) == "missing"
