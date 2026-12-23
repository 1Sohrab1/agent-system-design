"""Immutable typed messages and responses for chat completion providers."""

from __future__ import annotations

from enum import StrEnum
from typing import Self

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StrictInt,
    StrictStr,
    field_validator,
    model_validator,
)


class ChatRole(StrEnum):
    """Roles accepted by the chat completion boundary."""

    SYSTEM = "system"
    USER = "user"
    ASSISTANT = "assistant"


class ChatMessage(BaseModel):
    """One validated message sent to a chat provider."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    role: ChatRole
    content: StrictStr = Field(min_length=1)

    @field_validator("content")
    @classmethod
    def _validate_content(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("message content must not be empty or whitespace-only")
        return value


class ChatUsage(BaseModel):
    """Optional token usage reported by a chat provider."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    prompt_tokens: StrictInt | None = Field(default=None, ge=0)
    completion_tokens: StrictInt | None = Field(default=None, ge=0)
    total_tokens: StrictInt | None = Field(default=None, ge=0)

    @model_validator(mode="after")
    def _validate_totals(self) -> Self:
        if (
            self.prompt_tokens is not None
            and self.total_tokens is not None
            and self.total_tokens < self.prompt_tokens
        ):
            raise ValueError("total_tokens must be greater than or equal to prompt_tokens")
        if (
            self.completion_tokens is not None
            and self.total_tokens is not None
            and self.total_tokens < self.completion_tokens
        ):
            raise ValueError("total_tokens must be greater than or equal to completion_tokens")
        return self


class ChatResponse(BaseModel):
    """One validated chat completion returned by an injected provider."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    returned_model: StrictStr = Field(min_length=1)
    content: StrictStr = Field(min_length=1)
    finish_reason: StrictStr | None = None
    usage: ChatUsage | None = None

    @field_validator("content")
    @classmethod
    def _validate_content(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("response content must not be empty or whitespace-only")
        return value

    @field_validator("finish_reason")
    @classmethod
    def _validate_finish_reason(cls, value: str | None) -> str | None:
        if value is not None and not value.strip():
            raise ValueError("finish_reason must not be empty or whitespace-only")
        return value
