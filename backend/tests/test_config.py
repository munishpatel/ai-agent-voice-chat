from pathlib import Path

import pytest
from pydantic import SecretStr

from app.core.config import Settings

BACKEND_DIR = Path(__file__).resolve().parents[1]


def test_env_file_is_absolute_backend_env() -> None:
    env_file = Settings.model_config["env_file"]

    assert isinstance(env_file, Path)
    assert env_file.is_absolute()
    assert env_file == BACKEND_DIR / ".env"


def test_env_file_does_not_depend_on_working_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)

    assert Settings.model_config["env_file"] == BACKEND_DIR / ".env"


def test_default_llm_model(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("LLM_MODEL", raising=False)

    settings = Settings(_env_file=None, qdrant_url="http://qdrant.test", qdrant_api_key="k")

    assert settings.llm_model == "claude-haiku-5-5"


def test_debug_is_off_by_default(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("DEBUG", raising=False)

    settings = Settings(_env_file=None, qdrant_url="http://qdrant.test", qdrant_api_key="k")

    assert settings.debug is False


def test_langfuse_and_elevenlabs_settings_load_from_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LANGFUSE_SECRET_KEY", "sk-lf-test")
    monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", "pk-lf-test")
    monkeypatch.setenv("LANGFUSE_BASE_URL", "https://langfuse.test")
    monkeypatch.setenv("ELEVENLABS_API_KEY", "el-test")
    monkeypatch.setenv("ELEVENLABS_VOICE_ID", "voice-123")

    settings = Settings(_env_file=None, qdrant_url="http://qdrant.test", qdrant_api_key="k")

    assert isinstance(settings.langfuse_secret_key, SecretStr)
    assert isinstance(settings.langfuse_public_key, SecretStr)
    assert isinstance(settings.elevenlabs_api_key, SecretStr)
    assert settings.langfuse_secret_key.get_secret_value() == "sk-lf-test"
    assert settings.langfuse_public_key.get_secret_value() == "pk-lf-test"
    assert settings.langfuse_base_url == "https://langfuse.test"
    assert settings.elevenlabs_api_key.get_secret_value() == "el-test"
    assert settings.elevenlabs_voice_id == "voice-123"
    assert "el-test" not in repr(settings)


def test_env_example_lists_every_setting() -> None:
    example = (BACKEND_DIR / ".env.example").read_text()
    names = {
        line.split("=", 1)[0]
        for line in example.splitlines()
        if line and not line.startswith("#") and "=" in line
    }

    for name in (
        "LANGFUSE_SECRET_KEY",
        "LANGFUSE_PUBLIC_KEY",
        "LANGFUSE_BASE_URL",
        "ELEVENLABS_API_KEY",
        "ELEVENLABS_VOICE_ID",
    ):
        assert name in names
    assert {name.lower() for name in names} <= set(Settings.model_fields)
