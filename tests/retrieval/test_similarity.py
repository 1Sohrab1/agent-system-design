from __future__ import annotations

import math
import sys

import pytest

from study_agent.embeddings import EmbeddingVector
from study_agent.retrieval import (
    VectorDimensionMismatchError,
    VectorValidationError,
    cosine_similarity,
    is_zero_vector,
)


def test_cosine_similarity_known_values() -> None:
    assert cosine_similarity((1.0, 0.0), (1.0, 0.0)) == 1.0
    assert cosine_similarity((1.0, 0.0), (-1.0, 0.0)) == -1.0
    assert cosine_similarity((1.0, 0.0), (0.0, 1.0)) == 0.0
    assert cosine_similarity((1.0, 1.0), (1.0, 0.0)) == pytest.approx(
        1.0 / math.sqrt(2.0),
    )
    assert cosine_similarity(EmbeddingVector((3.0, 4.0)), (6.0, 8.0)) == 1.0


def test_cosine_similarity_is_symmetric_and_range_bounded() -> None:
    left = (0.1, -0.2, 0.3, 0.4)
    right = (-0.5, 0.6, -0.7, 0.8)
    forward = cosine_similarity(left, right)
    backward = cosine_similarity(right, left)

    assert forward == backward
    assert -1.0 <= forward <= 1.0


def test_cosine_similarity_scales_large_and_small_vectors_without_overflow() -> None:
    large = sys.float_info.max
    assert cosine_similarity((large, 0.0), (large, 0.0)) == 1.0
    tiny = sys.float_info.min
    assert cosine_similarity((tiny, 0.0), (tiny, 0.0)) == 1.0


@pytest.mark.parametrize(
    "vector",
    [
        pytest.param((), id="empty"),
        pytest.param([], id="empty-list"),
        pytest.param((math.nan, 1.0), id="nan"),
        pytest.param((math.inf, 1.0), id="positive-inf"),
        pytest.param((-math.inf, 1.0), id="negative-inf"),
        pytest.param((True, 1.0), id="bool"),
        pytest.param(("1.0", 2.0), id="string-item"),
        pytest.param("1.0", id="string"),
        pytest.param(b"\x00", id="bytes"),
        pytest.param(None, id="none"),
    ],
)
def test_cosine_similarity_rejects_invalid_vectors(vector: object) -> None:
    with pytest.raises(VectorValidationError):
        cosine_similarity(vector, (1.0,))  # type: ignore[arg-type]


def test_cosine_similarity_rejects_dimension_mismatch_without_truncation_or_padding() -> None:
    with pytest.raises(VectorDimensionMismatchError) as exc_info:
        cosine_similarity((1.0, 2.0), (1.0, 2.0, 3.0))

    assert exc_info.value.expected == 2
    assert exc_info.value.actual == 3
    assert "dimension mismatch" in str(exc_info.value)


def test_cosine_similarity_explicitly_handles_zero_norm_vectors() -> None:
    assert cosine_similarity((0.0, 0.0), (1.0, 0.0)) == 0.0
    assert cosine_similarity((1.0, 0.0), (0.0, 0.0)) == 0.0
    assert cosine_similarity((0.0, 0.0), (0.0, 0.0)) == 0.0
    assert cosine_similarity((-0.0, 0.0), (1.0, 0.0)) == 0.0
    assert is_zero_vector((0.0, 0.0, -0.0)) is True
    assert is_zero_vector((0.0, 1e-12)) is False


def test_is_zero_vector_validates_input() -> None:
    with pytest.raises(VectorValidationError):
        is_zero_vector(())
