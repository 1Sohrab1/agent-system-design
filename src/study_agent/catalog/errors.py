"""Public exceptions raised by the OpenRouter model catalog client.

Exception messages contain only URLs, status codes, and validation details.
They never include API keys, authorization headers, or raw response bodies.
"""

from __future__ import annotations


class ModelCatalogError(Exception):
    """Base class for all model catalog failures."""


class ModelCatalogConfigurationError(ModelCatalogError):
    """Raised when catalog client configuration is missing or invalid."""

    def __init__(self, detail: str) -> None:
        self.detail = detail
        super().__init__(f"Invalid model catalog configuration: {detail}.")


class ModelCatalogRequestError(ModelCatalogError):
    """Raised when a model catalog HTTP request fails."""

    def __init__(self, detail: str, *, status_code: int | None = None) -> None:
        self.detail = detail
        self.status_code = status_code

        parts = [detail]
        if status_code is not None:
            parts.append(f"HTTP {status_code}")
        super().__init__("Model catalog request failed: " + "; ".join(parts) + ".")


class ModelCatalogAccessDeniedError(ModelCatalogRequestError):
    """Raised when OpenRouter denies a catalog request with HTTP 403.

    This is not a transient error and is never retried automatically.
    """

    def __init__(self) -> None:
        super().__init__(
            "OpenRouter denied access; verify API key permissions and network policy",
            status_code=403,
        )


class ModelCatalogResponseError(ModelCatalogError):
    """Raised when a model catalog response is malformed or incomplete."""

    def __init__(self, detail: str) -> None:
        self.detail = detail
        super().__init__(f"Invalid model catalog response: {detail}.")


class ModelSelectionError(Exception):
    """Raised when persisted model selection configuration cannot be used."""

    def __init__(self, detail: str) -> None:
        self.detail = detail
        super().__init__(f"Invalid model selection configuration: {detail}.")
