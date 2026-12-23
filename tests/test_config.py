from pathlib import Path

import pytest
from pydantic import SecretStr

from study_agent.config.settings import Settings

_ENV_VARS = (
    "OPENROUTER_API_KEY",
    "OPENROUTER_BASE_URL",
    "OPENROUTER_EMBEDDING_MODEL",
    "OLLAMA_BASE_URL",
    "OLLAMA_MODEL",
    "STUDY_AGENT_DATA_DIR",
)


@pytest.fixture(autouse=True)
def clear_settings_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in _ENV_VARS:
        monkeypatch.delenv(name, raising=False)


def test_default_settings_load_correctly() -> None:
    settings = Settings(_env_file=None)

    assert settings.openrouter_api_key is None
    assert settings.openrouter_base_url == "https://openrouter.ai/api/v1"
    assert settings.data_dir == Path("data")


def test_environment_variables_override_defaults(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-openrouter-key")
    monkeypatch.setenv("OPENROUTER_BASE_URL", "https://example.test/api/v1")
    monkeypatch.setenv("STUDY_AGENT_DATA_DIR", "test-data")

    settings = Settings(_env_file=None)

    assert settings.openrouter_base_url == "https://example.test/api/v1"
    assert settings.data_dir == Path("test-data")


def test_legacy_model_and_ollama_environment_variables_are_ignored(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("OPENROUTER_EMBEDDING_MODEL", "legacy/embedding-model")
    monkeypatch.setenv("OLLAMA_BASE_URL", "http://ollama.test:11434")
    monkeypatch.setenv("OLLAMA_MODEL", "test-local-model")

    settings = Settings(_env_file=None)

    assert set(Settings.model_fields) == {
        "openrouter_api_key",
        "openrouter_base_url",
        "data_dir",
    }
    assert not hasattr(settings, "openrouter_embedding_model")
    assert not hasattr(settings, "ollama_base_url")
    assert not hasattr(settings, "ollama_model")


def test_data_dir_is_a_path(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    expected = tmp_path / "course-data"
    monkeypatch.setenv("STUDY_AGENT_DATA_DIR", str(expected))

    settings = Settings(_env_file=None)

    assert isinstance(settings.data_dir, Path)
    assert settings.data_dir == expected


def test_api_keys_are_secret_values(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENROUTER_API_KEY", "super-secret-key")

    settings = Settings(_env_file=None)

    assert isinstance(settings.openrouter_api_key, SecretStr)
    assert settings.openrouter_api_key.get_secret_value() == "super-secret-key"
    assert "super-secret-key" not in repr(settings)
    assert "super-secret-key" not in repr(settings.openrouter_api_key)


def test_missing_optional_credentials_do_not_prevent_initialization() -> None:
    settings = Settings(_env_file=None)

    assert settings.openrouter_api_key is None


def test_dotenv_file_is_loaded(tmp_path: Path) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text(
        "OPENROUTER_API_KEY=file-key\nOPENROUTER_BASE_URL=https://example.test/api/v1\n",
        encoding="utf-8",
    )

    settings = Settings(_env_file=env_file)

    assert settings.openrouter_api_key is not None
    assert settings.openrouter_api_key.get_secret_value() == "file-key"
    assert settings.openrouter_base_url == "https://example.test/api/v1"
