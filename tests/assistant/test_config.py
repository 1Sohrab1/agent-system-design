"""Configuration loading tests."""

from pathlib import Path

import pytest

from assistant.config import load_settings
from assistant.errors import ConfigurationError


def test_loads_settings_from_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    monkeypatch.setenv("GEMINI_MODEL", "gemini-test")
    monkeypatch.setenv("PDF_PATH", "data/custom.pdf")

    settings = load_settings()

    assert settings.gemini_api_key.get_secret_value() == "test-key"
    assert settings.gemini_model == "gemini-test"
    assert settings.pdf_path == Path("data/custom.pdf")


def test_defaults_when_optional_variables_missing(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    monkeypatch.delenv("GEMINI_MODEL", raising=False)
    monkeypatch.delenv("PDF_PATH", raising=False)

    settings = load_settings()

    assert settings.gemini_model == "gemini-3.8-flash"
    assert settings.pdf_path == Path("data/document.pdf")


def test_blank_api_key_is_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "   ")

    with pytest.raises(ConfigurationError):
        load_settings()
