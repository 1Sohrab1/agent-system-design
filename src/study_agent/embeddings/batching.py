"""Deterministic input hashing and batch planning for embedding runs."""

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from pathlib import Path

from study_agent.chunking.models import Chunk
from study_agent.embeddings.config import EmbeddingConfig
from study_agent.embeddings.errors import (
    EmbeddingConfigurationError,
    EmbeddingInputError,
)

_BATCH_INPUT_PATH = Path("<embedding-batches>")


def compute_input_sha256(text: str) -> str:
    """Return the lowercase SHA-256 hex digest of exact UTF-8 input text.

    The text is encoded as-is: no trimming, normalization, rewriting, or
    metadata is included.
    """

    if not isinstance(text, str):
        raise EmbeddingInputError(_BATCH_INPUT_PATH, "input text must be a string")
    try:
        encoded = text.encode("utf-8")
    except UnicodeEncodeError as exc:
        raise EmbeddingInputError(
            _BATCH_INPUT_PATH,
            "input text cannot be encoded as UTF-8",
        ) from exc
    return hashlib.sha256(encoded).hexdigest()


def plan_embedding_batches(
    chunks: Sequence[Chunk],
    *,
    config: EmbeddingConfig | None = None,
) -> tuple[tuple[Chunk, ...], ...]:
    """Group chunks into deterministic batches while preserving source order.

    Every batch respects ``config.batch_size``, ``config.max_input_chars``, and
    ``config.max_batch_chars``. Chunks are never split, truncated, or modified.
    Empty chunk input raises :class:`EmbeddingInputError`; a typed embedding
    error is also raised when a chunk exceeds a configured limit.
    """

    if config is not None and not isinstance(config, EmbeddingConfig):
        raise EmbeddingConfigurationError("embedding config must be an EmbeddingConfig")
    settings = config if config is not None else EmbeddingConfig()

    if isinstance(chunks, (str, bytes, bytearray, memoryview)) or not isinstance(
        chunks,
        Sequence,
    ):
        raise EmbeddingInputError(
            _BATCH_INPUT_PATH,
            "chunks must be a sequence of Chunk objects",
        )

    ordered = tuple(chunks)
    if not ordered:
        raise EmbeddingInputError(_BATCH_INPUT_PATH, "chunks must contain at least one chunk")

    batches: list[tuple[Chunk, ...]] = []
    current: list[Chunk] = []
    current_chars = 0

    for position, chunk in enumerate(ordered):
        if not isinstance(chunk, Chunk):
            raise EmbeddingInputError(
                _BATCH_INPUT_PATH,
                f"item at position {position} must be a Chunk",
            )
        if not chunk.text.strip():
            raise EmbeddingInputError(
                _BATCH_INPUT_PATH,
                f"chunk at position {position} (id {chunk.chunk_id}) must not be empty "
                "or whitespace-only",
            )

        text_chars = len(chunk.text)
        if text_chars > settings.max_input_chars:
            raise EmbeddingInputError(
                _BATCH_INPUT_PATH,
                f"chunk at position {position} (id {chunk.chunk_id}) exceeds "
                f"max_input_chars ({settings.max_input_chars})",
            )
        if text_chars > settings.max_batch_chars:
            raise EmbeddingInputError(
                _BATCH_INPUT_PATH,
                f"chunk at position {position} (id {chunk.chunk_id}) exceeds "
                f"max_batch_chars ({settings.max_batch_chars})",
            )

        if current and (
            len(current) >= settings.batch_size
            or current_chars + text_chars > settings.max_batch_chars
        ):
            batches.append(tuple(current))
            current = []
            current_chars = 0

        current.append(chunk)
        current_chars += text_chars

    if current:
        batches.append(tuple(current))
    return tuple(batches)
