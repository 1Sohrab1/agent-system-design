"""Shared fixtures for the assistant test-suite."""

from collections.abc import Iterator

import pytest

from assistant.config import Settings, load_settings


@pytest.fixture(autouse=True)
def isolated_settings(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Ignore any local `.env` file and reset the settings cache around each test."""
    monkeypatch.setitem(Settings.model_config, "env_file", None)
    load_settings.cache_clear()
    yield
    load_settings.cache_clear()
