"""Deterministic cosine similarity with strict vector validation.

Similarity is computed from scaled values to avoid overflow and underflow.
Vectors are never truncated or padded: a dimension mismatch is always an
error. A zero-norm vector is explicitly treated as having similarity ``0.0``
with every other vector instead of dividing by zero.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

from pydantic import ValidationError

from study_agent.embeddings.models import EmbeddingVector
from study_agent.retrieval.errors import (
    SimilarityError,
    VectorDimensionMismatchError,
    VectorValidationError,
)

VectorInput = EmbeddingVector | Sequence[float]


def validate_embedding_vector(vector: VectorInput) -> EmbeddingVector:
    """Validate a numeric vector and return an immutable ``EmbeddingVector``."""

    if isinstance(vector, EmbeddingVector):
        return vector
    if isinstance(vector, (str, bytes, bytearray, memoryview)) or not isinstance(
        vector,
        Sequence,
    ):
        raise VectorValidationError("embedding vector must be a sequence of numbers")
    try:
        return EmbeddingVector(tuple(vector))
    except (ValidationError, TypeError) as exc:
        raise VectorValidationError(_validation_detail(exc)) from exc


def is_zero_vector(vector: VectorInput) -> bool:
    """Return whether a valid vector has zero norm."""

    validated = validate_embedding_vector(vector)
    return all(value == 0.0 for value in validated.root)


def cosine_similarity(left: VectorInput, right: VectorInput) -> float:
    """Return the cosine similarity between two non-empty finite vectors.

    Both vectors must have the same positive length. A zero-norm vector on
    either side yields ``0.0`` explicitly. The result is clamped only against
    floating-point rounding drift so it always lies in ``[-1.0, 1.0]``.
    """

    left_vector = validate_embedding_vector(left)
    right_vector = validate_embedding_vector(right)
    if len(left_vector.root) != len(right_vector.root):
        raise VectorDimensionMismatchError(
            expected=len(left_vector.root),
            actual=len(right_vector.root),
        )

    scaled_left = _scale_vector(left_vector.root)
    scaled_right = _scale_vector(right_vector.root)
    if scaled_left is None or scaled_right is None:
        return 0.0

    dot = math.fsum(a * b for a, b in zip(scaled_left, scaled_right, strict=True))
    left_norm = math.sqrt(math.fsum(value * value for value in scaled_left))
    right_norm = math.sqrt(math.fsum(value * value for value in scaled_right))
    if left_norm == 0.0 or right_norm == 0.0:
        return 0.0
    score = dot / (left_norm * right_norm)
    if not math.isfinite(score):
        raise SimilarityError("cosine similarity did not produce a finite value")
    return max(-1.0, min(1.0, score))


def _scale_vector(vector: tuple[float, ...]) -> tuple[float, ...] | None:
    scale = max(abs(value) for value in vector)
    if scale == 0.0:
        return None
    return tuple(value / scale for value in vector)


def _validation_detail(exc: ValidationError | TypeError) -> str:
    if isinstance(exc, TypeError):
        return "embedding vector must be a sequence of numbers"
    errors = exc.errors()
    if not errors:
        return "validation failed"
    return str(errors[0].get("msg", "validation failed"))
