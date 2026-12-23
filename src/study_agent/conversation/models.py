"""Immutable typed conversation state.

Only user and assistant roles are representable. Client-supplied system
messages therefore cannot enter stored history or prompt history.
"""

from __future__ import annotations

import re
from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field, StrictStr, field_validator

_ID_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,127}$")


class ConversationRole(StrEnum):
    """Roles allowed in conversation history and prompt history."""

    USER = "user"
    ASSISTANT = "assistant"


class ConversationMessage(BaseModel):
    """One validated user or assistant message in a conversation."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    role: ConversationRole
    content: StrictStr = Field(min_length=1)

    @field_validator("content")
    @classmethod
    def _validate_content(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("message content must not be empty or whitespace-only")
        return value


class Conversation(BaseModel):
    """An immutable snapshot of one bounded conversation."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    conversation_id: StrictStr = Field(pattern=_ID_PATTERN.pattern)
    messages: tuple[ConversationMessage, ...] = ()

    @property
    def total_chars(self) -> int:
        """Return the total character count of all stored messages."""

        return sum(len(message.content) for message in self.messages)
