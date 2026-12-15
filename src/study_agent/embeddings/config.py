"""Immutable operational configuration for embedding requests.

Provider identity, credentials, model selection, and vector dimensions are
deliberately excluded. Those are supplied by :class:`study_agent.config.settings.Settings`
and by the provider response.
"""

from __future__ import annotations

from typing import Self

from pydantic import BaseModel, ConfigDict, Field, FiniteFloat, model_validator


class EmbeddingConfig(BaseModel):
    """Limits and retry policy for one embedding run.

    ``max_retries`` counts retries after the initial request, so the total
    number of attempts is ``max_retries + 1``. Character limits are Unicode
    code-point counts, not token counts; no tokenizer is assumed.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    batch_size: int = Field(
        default=32,
        ge=1,
        le=128,
        description="Maximum number of inputs sent in one embedding request.",
    )
    max_batch_chars: int = Field(
        default=16_000,
        ge=1,
        description="Maximum total characters across one embedding request.",
    )
    max_input_chars: int = Field(
        default=8_000,
        ge=1,
        description="Maximum characters allowed in one embedding input.",
    )
    request_timeout_seconds: FiniteFloat = Field(
        default=120.0,
        gt=0.0,
        le=300.0,
        description="Overall timeout for one embedding request, in seconds.",
    )
    max_retries: int = Field(
        default=3,
        ge=0,
        le=5,
        description="Retries after the initial attempt; total attempts are max_retries + 1.",
    )
    retry_base_seconds: FiniteFloat = Field(
        default=1.0,
        gt=0.0,
        le=30.0,
        description="Initial exponential-backoff delay, in seconds.",
    )
    retry_max_seconds: FiniteFloat = Field(
        default=30.0,
        gt=0.0,
        le=120.0,
        description="Maximum exponential-backoff delay, in seconds.",
    )

    @model_validator(mode="after")
    def _validate_relationships(self) -> Self:
        if self.max_input_chars > self.max_batch_chars:
            raise ValueError("max_input_chars must be less than or equal to max_batch_chars")
        if self.retry_base_seconds > self.retry_max_seconds:
            raise ValueError("retry_base_seconds must be less than or equal to retry_max_seconds")
        return self
