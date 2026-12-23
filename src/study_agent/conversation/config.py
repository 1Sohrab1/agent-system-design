"""Immutable bounds for bounded in-memory conversation history."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field, StrictInt


class ConversationConfig(BaseModel):
    """Limits used when storing and trimming conversation history.

    Limits count messages and Unicode characters, not tokens. Older messages
    are trimmed deterministically; stored message content is never truncated.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    max_messages: StrictInt = Field(
        default=10,
        ge=0,
        le=50,
        description="Maximum number of user/assistant messages kept in history.",
    )
    max_chars: StrictInt = Field(
        default=6000,
        ge=1,
        le=100_000,
        description="Maximum total characters kept across stored history messages.",
    )
