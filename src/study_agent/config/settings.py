"""Centralized application settings.

Configuration is read from environment variables and, when present, a ``.env``
file in the current working directory. No network access or filesystem writes
occur during settings initialization.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Settings for the study agent.

    Environment aliases are explicit so that the public configuration contract
    is independent of the Python attribute names.
    """

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=True,
        extra="ignore",
        populate_by_name=True,
    )

    # OpenRouter
    openrouter_api_key: SecretStr | None = Field(
        default=None,
        validation_alias="OPENROUTER_API_KEY",
        description="API key used to access OpenRouter.",
    )
    openrouter_base_url: str = Field(
        default="https://openrouter.ai/api/v1",
        validation_alias="OPENROUTER_BASE_URL",
        description="Base URL for the OpenRouter API.",
    )
    openrouter_embedding_model: str | None = Field(
        default=None,
        validation_alias="OPENROUTER_EMBEDDING_MODEL",
        description="OpenRouter model identifier used for text embeddings.",
    )

    # Ollama
    ollama_base_url: str = Field(
        default="http://localhost:11434",
        validation_alias="OLLAMA_BASE_URL",
        description="Base URL for the local Ollama server.",
    )
    ollama_model: str | None = Field(
        default=None,
        validation_alias="OLLAMA_MODEL",
        description="Ollama model identifier used for generation.",
    )

    # Application
    data_dir: Path = Field(
        default=Path("data"),
        validation_alias="STUDY_AGENT_DATA_DIR",
        description="Root directory for raw data, processed data, and indexes.",
    )


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return a process-wide settings instance."""

    return Settings()
