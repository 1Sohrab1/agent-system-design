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


class EmbeddingManifestError(EmbeddingError):
    """Raised when an embedding manifest cannot be read, written, or built."""

    def __init__(self, path: Path, detail: str) -> None:
        self.path = path
        self.detail = detail
        super().__init__(f"Embedding manifest failed for '{path}': {detail}.")


class EmbeddingManifestRecoveryRequiredError(EmbeddingManifestError):
    """Raised when an index was published but its manifest is still missing."""

    def __init__(self, output_path: Path, manifest_path: Path, detail: str) -> None:
        self.output_path = output_path
        self.manifest_path = manifest_path
        self.failure_detail = detail
        super().__init__(
            manifest_path,
            f"embedding index was published at '{output_path}' but manifest publication "
            f"failed ({detail}); the index is incomplete without a validated manifest. "
            "Re-run with --resume to publish the manifest from the published index "
            "without provider requests",
        )


class EmbeddingManifestExistsError(EmbeddingError):
    """Raised when an embedding manifest already exists."""

    def __init__(self, path: Path) -> None:
        self.path = path
        super().__init__(
            f"Embedding manifest already exists: {path}. Remove or rename it first.",
        )


class EmbeddingIndexError(EmbeddingError):
    """Base class for failures loading a persisted embedding index."""

    def __init__(self, path: Path, detail: str) -> None:
        self.path = path
        self.detail = detail
        super().__init__(f"Cannot load embedding index '{path}': {detail}.")


class EmbeddingIndexNotFoundError(EmbeddingIndexError):
    """Raised when an embedding index or its required manifest is missing."""


class EmbeddingIndexValidationError(EmbeddingIndexError):
    """Raised when an embedding index or manifest is malformed or unsupported."""


class EmbeddingIndexIncompatibleError(EmbeddingError):
    """Raised when an existing embedding index is incompatible with expectations."""

    def __init__(self, mismatches: tuple[str, ...]) -> None:
        self.mismatches = mismatches
        details = "; ".join(mismatches) if mismatches else "compatibility check failed"
        super().__init__(f"Embedding index is incompatible: {details}.")
