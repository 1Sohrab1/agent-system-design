"""Public exceptions raised by the embedding API.

Exception messages intentionally contain only paths, status codes, provider
codes, and caller-supplied detail. They never include API keys, authorization
headers, or secret values.
"""

from __future__ import annotations

from pathlib import Path


class EmbeddingError(Exception):
    """Base class for all embedding failures."""


class EmbeddingInputError(EmbeddingError):
    """Raised when chunk input cannot be read or is invalid for embedding."""

    def __init__(self, path: Path, detail: str) -> None:
        self.path = path
        self.detail = detail
        super().__init__(f"Cannot embed input '{path}': {detail}.")


class EmbeddingConfigurationError(EmbeddingError):
    """Raised when embedding configuration is missing or invalid."""

    def __init__(self, detail: str) -> None:
        self.detail = detail
        super().__init__(f"Invalid embedding configuration: {detail}.")


class EmbeddingProviderError(EmbeddingError):
    """Raised when an embedding provider request fails."""

    def __init__(
        self,
        detail: str,
        *,
        status_code: int | None = None,
        provider_code: str | int | None = None,
    ) -> None:
        self.detail = detail
        self.status_code = status_code
        self.provider_code = provider_code

        parts = [detail]
        if status_code is not None:
            parts.append(f"HTTP {status_code}")
        if provider_code is not None:
            parts.append(f"provider code {provider_code}")
        super().__init__("Embedding provider request failed: " + "; ".join(parts) + ".")


class EmbeddingResponseError(EmbeddingError):
    """Raised when an embedding response is malformed or incomplete."""

    def __init__(self, detail: str) -> None:
        self.detail = detail
        super().__init__(f"Invalid embedding response: {detail}.")


class EmbeddingPersistenceError(EmbeddingError):
    """Raised when embedding JSONL persistence fails or is invalid."""

    def __init__(self, path: Path, detail: str) -> None:
        self.path = path
        self.detail = detail
        super().__init__(f"Embedding persistence failed for '{path}': {detail}.")


class EmbeddingsOutputExistsError(EmbeddingError):
    """Raised when the embedding output already exists."""

    def __init__(self, path: Path) -> None:
        self.path = path
        super().__init__(f"Embedding output already exists: {path}. Remove or rename it first.")


class EmbeddingsOutputPathError(EmbeddingError):
    """Raised when an embedding output path escapes the allowed directory."""

    def __init__(self, path: Path, output_dir: Path) -> None:
        self.path = path
        self.output_dir = output_dir
        super().__init__(f"Embedding output path '{path}' must be inside '{output_dir}'.")
