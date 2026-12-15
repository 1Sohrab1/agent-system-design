"""Immutable data contracts for embedding responses and persisted records.

This module deliberately contains no provider, batching, persistence, or
network logic. It defines only the validated shapes that later embedding
substeps will produce and persist.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Self

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    RootModel,
    StrictInt,
    field_validator,
    model_validator,
)

from study_agent.chunking.models import ChunkContentKind

_SHA256_PATTERN = r"^[0-9a-f]{64}$"


class _FrozenModel(BaseModel):
    """Base model whose instances cannot be mutated after construction."""

    model_config = ConfigDict(frozen=True)


class EmbeddingVector(RootModel[tuple[float, ...]]):
    """A non-empty, finite sequence of embedding values.

    Values are stored as floats. Integers are accepted and converted.
    Booleans, strings, nulls, NaN, and infinities are rejected, as are raw
    byte containers such as ``bytes``, ``bytearray``, and ``memoryview``.
    Typed numeric sequences such as ``array.array`` are accepted.
    """

    model_config = ConfigDict(frozen=True)

    root: tuple[float, ...]

    @field_validator("root", mode="before")
    @classmethod
    def _validate_values(cls, value: object) -> tuple[float, ...]:
        if isinstance(value, (str, bytes, bytearray, memoryview)) or not isinstance(
            value, Sequence
        ):
            raise ValueError("embedding vector must be a sequence of numbers")

        values = tuple(value)
        if not values:
            raise ValueError("embedding vector must not be empty")

        normalized: list[float] = []
        for item in values:
            if isinstance(item, bool) or not isinstance(item, (int, float)):
                raise ValueError("embedding vector values must be numbers")
            try:
                number = float(item)
            except OverflowError as exc:
                raise ValueError("embedding vector values must be finite") from exc
            if not math.isfinite(number):
                raise ValueError("embedding vector values must be finite")
            normalized.append(number)
        return tuple(normalized)


class EmbeddingUsage(_FrozenModel):
    """Optional token usage reported by an embedding provider."""

    prompt_tokens: StrictInt | None = Field(default=None, ge=0)
    total_tokens: StrictInt | None = Field(default=None, ge=0)

    @model_validator(mode="after")
    def _validate_token_totals(self) -> Self:
        if (
            self.prompt_tokens is not None
            and self.total_tokens is not None
            and self.total_tokens < self.prompt_tokens
        ):
            raise ValueError("total_tokens must be greater than or equal to prompt_tokens")
        return self


class EmbeddingBatch(_FrozenModel):
    """One provider response, preserving the order of returned vectors.

    ``vectors`` and ``indexes`` are positionally aligned: ``indexes[i]`` is the
    provider index belonging to ``vectors[i]``. The order is not normalized;
    later layers may reorder vectors only after validating the indexes.
    """

    returned_model: str = Field(min_length=1)
    dimensions: StrictInt = Field(gt=0)
    vectors: tuple[EmbeddingVector, ...] = Field(min_length=1)
    indexes: tuple[StrictInt, ...] = Field(min_length=1)
    usage: EmbeddingUsage | None = None

    @model_validator(mode="after")
    def _validate_batch(self) -> Self:
        if len(self.indexes) != len(self.vectors):
            raise ValueError("indexes and vectors must have the same length")
        if any(index < 0 for index in self.indexes):
            raise ValueError("response indexes must be nonnegative")
        if len(set(self.indexes)) != len(self.indexes):
            raise ValueError("response indexes must be unique")
        if any(index >= len(self.vectors) for index in self.indexes):
            raise ValueError("response indexes must be less than the vector count")
        if any(len(vector.root) != self.dimensions for vector in self.vectors):
            raise ValueError("all vectors must match dimensions")
        return self


class EmbeddingRecord(_FrozenModel):
    """One persisted vector and the chunk metadata needed to audit it.

    The full chunk text is intentionally not stored. ``chunk_id`` joins this
    record to the chunk JSONL, and ``input_sha256`` binds the vector to the
    exact text that was embedded.
    """

    embedding_version: str = Field(min_length=1)
    provider: str = Field(min_length=1)
    requested_model: str = Field(min_length=1)
    returned_model: str = Field(min_length=1)
    dimensions: StrictInt = Field(gt=0)
    chunk_id: str = Field(pattern=_SHA256_PATTERN)
    chunk_index: StrictInt = Field(ge=0)
    chunking_version: str = Field(min_length=1)
    source_filename: str = Field(min_length=1)
    page_start: StrictInt = Field(ge=1)
    page_end: StrictInt = Field(ge=1)
    content_kind: ChunkContentKind
    heading_path: tuple[str, ...]
    overlap_chars: StrictInt = Field(ge=0)
    chunk_char_count: StrictInt = Field(ge=1)
    input_chars: StrictInt = Field(ge=1)
    input_sha256: str = Field(pattern=_SHA256_PATTERN)
    vector: EmbeddingVector

    @model_validator(mode="after")
    def _validate_record(self) -> Self:
        if self.page_start > self.page_end:
            raise ValueError("page_start must be less than or equal to page_end")
        if len(self.vector.root) != self.dimensions:
            raise ValueError("vector length must match dimensions")
        if self.overlap_chars > self.chunk_char_count:
            raise ValueError("overlap_chars must not exceed chunk_char_count")
        return self
