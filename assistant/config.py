"""Environment-driven configuration loaded from env vars and an optional `.env`."""

from functools import lru_cache
from pathlib import Path

from pydantic import SecretStr, ValidationError, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from assistant.errors import ConfigurationError


class Settings(BaseSettings):
    """Runtime settings; secrets are kept as SecretStr to avoid accidental logging."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        frozen=True,
    )

    # Populated from the environment; a blank or missing key is rejected below.
    openrouter_api_key: SecretStr = SecretStr("")
    openrouter_model: str = "openrouter/auto"
    openrouter_base_url: str = "https://openrouter.ai/api/v1"
    pdf_path: Path = Path("data/document.pdf")

    @field_validator("openrouter_api_key")
    @classmethod
    def _api_key_not_blank(cls, value: SecretStr) -> SecretStr:
        if not value.get_secret_value().strip():
            raise ValueError("OPENROUTER_API_KEY must not be empty")
        return value

    @field_validator("openrouter_model")
    @classmethod
    def _model_not_blank(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("OPENROUTER_MODEL must not be empty")
        return stripped


@lru_cache(maxsize=1)
def load_settings() -> Settings:
    """Load settings once per process; translate validation failures to a UI-safe error."""
    try:
        return Settings()
    except ValidationError as error:
        raise ConfigurationError(
            "پیکربندی نامعتبر است. لطفاً OPENROUTER_API_KEY را تنظیم کنید "
            "(فایل .env.example را به .env کپی کرده و مقدار واقعی کلید را وارد کنید)."
        ) from error
