"""Typed failures for conversation state and history validation."""

from __future__ import annotations


class ConversationError(Exception):
    """Base class for conversation failures."""


class ConversationConfigurationError(ConversationError):
    """Raised when conversation storage is configured invalidly."""

    def __init__(self, detail: str) -> None:
        self.detail = detail
        super().__init__(f"Invalid conversation configuration: {detail}.")


class ConversationValidationError(ConversationError):
    """Raised when a conversation ID, message, or history is invalid."""

    def __init__(self, detail: str) -> None:
        self.detail = detail
        super().__init__(f"Invalid conversation data: {detail}.")


class ConversationNotFoundError(ConversationError):
    """Raised when a requested conversation does not exist in the store."""

    def __init__(self, detail: str = "conversation was not found") -> None:
        self.detail = detail
        super().__init__("Conversation not found.")
