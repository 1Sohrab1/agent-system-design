"""Deterministic validation helpers for conversation identifiers and history."""

from __future__ import annotations

import re
from collections.abc import Sequence

from study_agent.conversation.errors import ConversationValidationError
from study_agent.conversation.models import ConversationMessage

_ID_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,127}$")


def validate_conversation_id(value: object) -> str:
    """Validate and return one stable conversation identifier."""

    if not isinstance(value, str):
        raise ConversationValidationError("conversation ID must be a string")
    if _ID_PATTERN.fullmatch(value) is None:
        raise ConversationValidationError(
            "conversation ID must be 1-128 ASCII letters, digits, underscores, or hyphens",
        )
    return value


def validate_conversation_messages(messages: object) -> tuple[ConversationMessage, ...]:
    """Validate that a history value is a sequence of allowed-role messages."""

    if isinstance(messages, (str, bytes, bytearray, memoryview)) or not isinstance(
        messages,
        Sequence,
    ):
        raise ConversationValidationError("history must be a sequence of conversation messages")

    values = tuple(messages)
    for index, message in enumerate(values):
        if not isinstance(message, ConversationMessage):
            raise ConversationValidationError(
                f"history message at index {index} must be a ConversationMessage",
            )
        if not message.content.strip():
            raise ConversationValidationError(
                f"history message at index {index} must not be blank",
            )
    return values
