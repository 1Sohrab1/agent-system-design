from __future__ import annotations

import json
from typing import Any

import pytest
from pydantic import ValidationError

from study_agent.chunking.models import ChunkContentKind
from study_agent.embeddings import (
    EmbeddingBatch,
    EmbeddingRecord,
    EmbeddingUsage,
    EmbeddingVector,
)

_MODEL = "nvidia/nemotron-3.5-embed-1b:free"
_CHUNK_ID = "a" * 64
_INPUT_SHA256 = "b" * 64
_RECORD_FIELDS = {
    "embedding_version",
    "provider",
    "requested_model",
    "returned_model",
    "dimensions",
    "chunk_id",
    "chunk_index",
    "chunking_version",
    "source_filename",
    "page_start",
    "page_end",
    "content_kind",
    "heading_path",
    "overlap_chars",
    "chunk_char_count",
    "input_chars",
    "input_sha256",
    "vector",
}


def _record(**overrides: Any) -> EmbeddingRecord:
    data: dict[str, Any] = {
        "embedding_version": "1",
        "provider": "openrouter",
        "requested_model": _MODEL,
        "returned_model": _MODEL,
        "dimensions": 3,
        "chunk_id": _CHUNK_ID,
        "chunk_index": 0,
        "chunking_version": "1",
        "source_filename": "book.pdf",
        "page_start": 1,
        "page_end": 1,
        "content_kind": ChunkContentKind.PROSE,
        "heading_path": (),
        "overlap_chars": 0,
        "chunk_char_count": 10,
        "input_chars": 10,
        "input_sha256": _INPUT_SHA256,
        "vector": EmbeddingVector([0.1, 0.2, 0.3]),
    }
    data.update(overrides)
    return EmbeddingRecord(**data)


def test_vector_accepts_numbers_and_converts_to_float() -> None:
    vector = EmbeddingVector([1, 2.5, -3])

    assert vector.root == (1.0, 2.5, -3.0)
    assert len(vector.root) == 3


def test_vector_accepts_root_keyword() -> None:
    vector = EmbeddingVector(root=[0.25, 0.75])

    assert vector.root == (0.25, 0.75)


@pytest.mark.parametrize("values", [[], ()])
def test_vector_rejects_empty_sequence(values: object) -> None:
    with pytest.raises(ValidationError, match="must not be empty"):
        EmbeddingVector(values)


@pytest.mark.parametrize(
    "value",
    [float("nan"), float("inf"), float("-inf")],
)
def test_vector_rejects_non_finite_values(value: float) -> None:
    with pytest.raises(ValidationError, match="must be finite"):
        EmbeddingVector([0.0, value])


@pytest.mark.parametrize("value", [True, False, "0.1", None])
def test_vector_rejects_non_numeric_values(value: object) -> None:
    with pytest.raises(ValidationError, match="must be numbers"):
        EmbeddingVector([0.0, value])


def test_vector_is_immutable() -> None:
    vector = EmbeddingVector([0.1])

    with pytest.raises(ValidationError):
        vector.root = (0.2,)


def test_batch_preserves_response_order_and_indexes() -> None:
    batch = EmbeddingBatch(
        returned_model=_MODEL,
        dimensions=3,
        vectors=(
            EmbeddingVector([0.1, 0.2, 0.3]),
            EmbeddingVector([0.4, 0.5, 0.6]),
        ),
        indexes=(1, 0),
        usage=EmbeddingUsage(prompt_tokens=10, total_tokens=10),
    )

    assert batch.indexes == (1, 0)
    assert [vector.root[0] for vector in batch.vectors] == [0.1, 0.4]


def test_batch_round_trips_through_json() -> None:
    batch = EmbeddingBatch(
        returned_model=_MODEL,
        dimensions=2,
        vectors=(EmbeddingVector([0.1, 0.2]), EmbeddingVector([0.3, 0.4])),
        indexes=(0, 1),
        usage=EmbeddingUsage(prompt_tokens=4, total_tokens=4),
    )

    restored = EmbeddingBatch.model_validate_json(batch.model_dump_json())

    assert restored == batch


def test_batch_rejects_empty_vectors() -> None:
    with pytest.raises(ValidationError):
        EmbeddingBatch(
            returned_model=_MODEL,
            dimensions=3,
            vectors=(),
            indexes=(),
        )


def test_batch_rejects_empty_indexes() -> None:
    with pytest.raises(ValidationError):
        EmbeddingBatch(
            returned_model=_MODEL,
            dimensions=3,
            vectors=(EmbeddingVector([0.1, 0.2, 0.3]),),
            indexes=(),
        )


@pytest.mark.parametrize("dimensions", [0, -1])
def test_batch_rejects_invalid_dimensions(dimensions: int) -> None:
    with pytest.raises(ValidationError):
        EmbeddingBatch(
            returned_model=_MODEL,
            dimensions=dimensions,
            vectors=(EmbeddingVector([0.1, 0.2, 0.3]),),
            indexes=(0,),
        )


def test_batch_rejects_vector_length_mismatch() -> None:
    with pytest.raises(ValidationError, match="all vectors must match dimensions"):
        EmbeddingBatch(
            returned_model=_MODEL,
            dimensions=3,
            vectors=(EmbeddingVector([0.1, 0.2]),),
            indexes=(0,),
        )


def test_batch_rejects_index_length_mismatch() -> None:
    with pytest.raises(ValidationError, match="same length"):
        EmbeddingBatch(
            returned_model=_MODEL,
            dimensions=3,
            vectors=(
                EmbeddingVector([0.1, 0.2, 0.3]),
                EmbeddingVector([0.4, 0.5, 0.6]),
            ),
            indexes=(0,),
        )


def test_batch_rejects_duplicate_indexes() -> None:
    with pytest.raises(ValidationError, match="must be unique"):
        EmbeddingBatch(
            returned_model=_MODEL,
            dimensions=3,
            vectors=(
                EmbeddingVector([0.1, 0.2, 0.3]),
                EmbeddingVector([0.4, 0.5, 0.6]),
            ),
            indexes=(0, 0),
        )


def test_batch_rejects_negative_index() -> None:
    with pytest.raises(ValidationError, match="must be nonnegative"):
        EmbeddingBatch(
            returned_model=_MODEL,
            dimensions=3,
            vectors=(EmbeddingVector([0.1, 0.2, 0.3]),),
            indexes=(-1,),
        )


def test_batch_rejects_out_of_range_index() -> None:
    with pytest.raises(ValidationError, match="less than the vector count"):
        EmbeddingBatch(
            returned_model=_MODEL,
            dimensions=3,
            vectors=(EmbeddingVector([0.1, 0.2, 0.3]),),
            indexes=(1,),
        )


@pytest.mark.parametrize(
    "usage",
    [
        {"prompt_tokens": -1},
        {"total_tokens": -1},
    ],
)
def test_usage_rejects_negative_tokens(usage: dict[str, int]) -> None:
    with pytest.raises(ValidationError):
        EmbeddingUsage(**usage)


def test_record_round_trips_and_preserves_metadata() -> None:
    record = _record(
        chunk_index=3,
        page_start=30,
        page_end=31,
        heading_path=("2.4 ARCHITECTURE", "نمونه"),
        content_kind=ChunkContentKind.MIXED,
        overlap_chars=5,
        chunk_char_count=10,
        input_chars=10,
    )

    restored = EmbeddingRecord.model_validate_json(record.model_dump_json())

    assert restored == record
    assert restored.heading_path == ("2.4 ARCHITECTURE", "نمونه")
    assert restored.content_kind is ChunkContentKind.MIXED


def test_record_serialization_has_required_fields_and_no_text() -> None:
    payload = json.loads(_record().model_dump_json())

    assert set(payload) == _RECORD_FIELDS
    assert "text" not in payload
    assert isinstance(payload["vector"], list)
    assert payload["vector"] == [0.1, 0.2, 0.3]
    assert payload["heading_path"] == []


def test_record_rejects_vector_length_mismatch() -> None:
    with pytest.raises(ValidationError, match="vector length must match dimensions"):
        _record(dimensions=4)


@pytest.mark.parametrize("dimensions", [0, -1])
def test_record_rejects_invalid_dimensions(dimensions: int) -> None:
    with pytest.raises(ValidationError):
        _record(dimensions=dimensions)


@pytest.mark.parametrize(
    ("page_start", "page_end"),
    [(2, 1), (0, 1), (1, 0)],
)
def test_record_rejects_invalid_page_range(page_start: int, page_end: int) -> None:
    with pytest.raises(ValidationError):
        _record(page_start=page_start, page_end=page_end)


@pytest.mark.parametrize("field", ["chunk_id", "input_sha256"])
@pytest.mark.parametrize(
    "value",
    [
        "a" * 63,
        "a" * 65,
        "A" * 64,
        "g" * 64,
    ],
)
def test_record_rejects_invalid_sha256(field: str, value: str) -> None:
    with pytest.raises(ValidationError):
        _record(**{field: value})


@pytest.mark.parametrize(
    "overrides",
    [
        {"chunk_index": -1},
        {"overlap_chars": -1},
        {"chunk_char_count": 0},
        {"input_chars": 0},
    ],
)
def test_record_rejects_negative_indexes_and_counts(overrides: dict[str, int]) -> None:
    with pytest.raises(ValidationError):
        _record(**overrides)


def test_record_rejects_overlap_larger_than_chunk() -> None:
    with pytest.raises(ValidationError, match="overlap_chars must not exceed"):
        _record(overlap_chars=11, chunk_char_count=10)


def test_record_rejects_invalid_content_kind() -> None:
    with pytest.raises(ValidationError):
        _record(content_kind="unknown")


@pytest.mark.parametrize(
    "field",
    [
        "embedding_version",
        "provider",
        "requested_model",
        "returned_model",
        "chunking_version",
        "source_filename",
    ],
)
def test_record_rejects_empty_required_strings(field: str) -> None:
    with pytest.raises(ValidationError):
        _record(**{field: ""})


def test_record_is_immutable() -> None:
    record = _record()

    with pytest.raises(ValidationError):
        record.provider = "other"
