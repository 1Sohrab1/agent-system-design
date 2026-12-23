"""Immutable configuration for deterministic local retrieval."""

from __future__ import annotations

import math
from enum import StrEnum
from typing import Self

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    FiniteFloat,
    StrictInt,
    field_validator,
    model_validator,
)


class RetrievalStrategy(StrEnum):
    """Supported retrieval scoring strategies."""

    COSINE = "cosine"


class RetrievalConfig(BaseModel):
    """Validated retrieval defaults and safety bounds.

    ``top_k`` is the number of ranked candidates returned by default.
    ``minimum_similarity`` is the inclusive cosine-similarity threshold in
    ``[-1.0, 1.0]``. ``max_evidence_count`` is the absolute cap on evidence
    chunks returned for one query; ``top_k`` cannot exceed it. No provider,
    credential, model, or index state is stored here.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    strategy: RetrievalStrategy = Field(
        default=RetrievalStrategy.COSINE,
        description="Similarity strategy used to rank evidence.",
    )
    top_k: StrictInt = Field(
        default=5,
        ge=1,
        le=50,
        description="Default number of ranked evidence chunks to return.",
    )
    minimum_similarity: FiniteFloat = Field(
        default=0.0,
        ge=-1.0,
        le=1.0,
        description="Inclusive minimum cosine similarity for evidence inclusion.",
    )
    max_evidence_count: StrictInt = Field(
        default=20,
        ge=1,
        le=100,
        description="Absolute upper bound on evidence chunks returned per query.",
    )

    @field_validator("minimum_similarity", mode="before")
    @classmethod
    def _validate_minimum_similarity_input(cls, value: object) -> object:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError("minimum_similarity must be a finite number")
        if not math.isfinite(float(value)):
            raise ValueError("minimum_similarity must be finite")
        return value

    @model_validator(mode="after")
    def _validate_evidence_bounds(self) -> Self:
        if self.top_k > self.max_evidence_count:
            raise ValueError("top_k must be less than or equal to max_evidence_count")
        return self
