"""Immutable operational configuration for chat completion requests.

Provider identity, credentials, base URL, and model selection are intentionally
excluded. They come from existing settings and persisted model selections.
"""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field, FiniteFloat, StrictInt


class ChatConfig(BaseModel):
    """Bounded timeout and output-size limits for one chat request.

    ``max_tokens`` is sent to the provider as an upper bound on generated
    tokens. Chat requests are never retried and never switch models.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    request_timeout_seconds: FiniteFloat = Field(
        default=120.0,
        gt=0.0,
        le=300.0,
        description="Overall timeout for one chat completion request, in seconds.",
    )
    max_tokens: StrictInt = Field(
        default=1200,
        ge=1,
        le=32_768,
        description="Maximum number of tokens requested for one completion.",
    )
