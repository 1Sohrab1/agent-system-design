"""Typed failures for chat completion providers.

Exception messages contain only sanitized details, status codes, and validation
locations. They never include API keys, authorization headers, raw response
bodies, or arbitrary provider text.
"""

from __future__ import annotations


class ChatError(Exception):
    """Base class for all chat-provider failures."""


class ChatConfigurationError(ChatError):
    """Raised when chat provider configuration is missing or invalid."""

    def __init__(self, detail: str) -> None:
        self.detail = detail
        super().__init__(f"Invalid chat configuration: {detail}.")


class ChatInputError(ChatError):
    """Raised when messages supplied to a chat provider are invalid."""

    def __init__(self, detail: str) -> None:
        self.detail = detail
        super().__init__(f"Invalid chat input: {detail}.")


class ChatProviderError(ChatError):
    """Raised when a chat completion request fails."""

    def __init__(
        self,
        detail: str,
        *,
        status_code: int | None = None,
    ) -> None:
        self.detail = detail
        self.status_code = status_code

        parts = [detail]
        if status_code is not None:
            parts.append(f"HTTP {status_code}")
        super().__init__("Chat provider request failed: " + "; ".join(parts) + ".")


class ChatTimeoutError(ChatProviderError):
    """Raised when a chat completion request times out."""


class ChatResponseError(ChatError):
    """Raised when a chat provider response is malformed or incomplete."""

    def __init__(self, detail: str) -> None:
        self.detail = detail
        super().__init__(f"Invalid chat response: {detail}.")
