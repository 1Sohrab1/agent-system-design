from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path

import pytest

from study_agent.chunking import Chunk, ChunkContentKind, ChunkSourcePage
from study_agent.chunking.splitter import CHUNKING_VERSION, make_chunk_id
from study_agent.embeddings import (
    EmbeddingIndexIncompatibleError,
    EmbeddingIndexValidationError,
    EmbeddingRecord,
    EmbeddingVector,
    LoadedEmbeddingIndex,
    build_embedding_manifest,
    compute_input_sha256,
)
from study_agent.retrieval import (
    RetrievalConfigurationError,
    RetrievalResult,
    RetrievalStatus,
    RetrievalValidationError,
    VectorDimensionMismatchError,
    VectorValidationError,
    retrieve_chunks,
)

_MODEL = "synthetic/embedding-model:free"
_PROVIDER = "fake-provider"


def _source_pages(page_start: int, page_end: int) -> tuple[ChunkSourcePage, ...]:
    return tuple(
        ChunkSourcePage(
            page_number=page,
            source_raw_sha256=f"{page:064x}",
            line_start=1,
            line_end=1,
            char_start=0,
            char_end=1,
            extraction_warnings=(),
            cleaning_warnings=(),
        )
        for page in range(page_start, page_end + 1)
    )


def _chunk(
    text: str,
    *,
    index: int,
    page_start: int = 1,
    page_end: int = 1,
    heading_path: tuple[str, ...] = ("Chapter 1",),
    content_kind: ChunkContentKind = ChunkContentKind.PROSE,
) -> Chunk:
    return Chunk(
        chunk_id=make_chunk_id(
            source_filename="book.pdf",
            page_start=page_start,
            page_end=page_end,
            first_line_start=1,
            text=text,
            chunking_version=CHUNKING_VERSION,
        ),
        chunk_index=index,
        chunking_version=CHUNKING_VERSION,
        source_filename="book.pdf",
        page_start=page_start,
        page_end=page_end,
        text=text,
        char_count=len(text),
        content_kind=content_kind,
        heading_path=heading_path,
        overlap_chars=0,
        source_pages=_source_pages(page_start, page_end),
    )


def _record_for_chunk(chunk: Chunk, vector: Sequence[float]) -> EmbeddingRecord:
    return EmbeddingRecord(
        embedding_version="1",
        provider=_PROVIDER,
        requested_model=_MODEL,
        returned_model=_MODEL,
        dimensions=len(vector),
        chunk_id=chunk.chunk_id,
        chunk_index=chunk.chunk_index,
        chunking_version=chunk.chunking_version,
        source_filename=chunk.source_filename,
        page_start=chunk.page_start,
        page_end=chunk.page_end,
        content_kind=chunk.content_kind,
        heading_path=chunk.heading_path,
        overlap_chars=chunk.overlap_chars,
        chunk_char_count=chunk.char_count,
        input_chars=len(chunk.text),
        input_sha256=compute_input_sha256(chunk.text),
        vector=EmbeddingVector(tuple(vector)),
    )


def _loaded_index(
    chunks: Sequence[Chunk],
    vectors: Sequence[Sequence[float]],
    *,
    index_path: Path | None = None,
) -> LoadedEmbeddingIndex:
    ordered_chunks = tuple(chunks)
    records = tuple(
        _record_for_chunk(chunk, vector)
        for chunk, vector in zip(ordered_chunks, vectors, strict=True)
    )
    manifest = build_embedding_manifest(
        input_path=Path("book.chunks.jsonl"),
        input_sha256="a" * 64,
        chunks=ordered_chunks,
        records=records,
    )
    resolved_index = Path("book.embeddings.jsonl") if index_path is None else index_path
    return LoadedEmbeddingIndex(
        index_path=resolved_index,
        manifest_path=Path(f"{resolved_index.name}.manifest.json"),
        chunks_path=Path("book.chunks.jsonl"),
        manifest=manifest,
        records=records,
        chunks=ordered_chunks,
    )


def test_retrieval_success_returns_exact_text_and_source_metadata() -> None:
    first = _chunk(
        "First exact source text with U+2028\u2028 separator.",
        index=0,
        page_start=2,
        page_end=3,
        heading_path=("Chapter 1", "Flip-Flops"),
        content_kind=ChunkContentKind.PROSE,
    )
    second = _chunk(
        "Second source text.",
        index=1,
        page_start=3,
        page_end=3,
        heading_path=("Chapter 2",),
        content_kind=ChunkContentKind.CODE,
    )
    index = _loaded_index((first, second), ((1.0, 0.0), (0.0, 1.0)))

    result = retrieve_chunks((1.0, 0.0), index, top_k=1)

    assert isinstance(result, RetrievalResult)
    assert result.status is RetrievalStatus.SUCCESS
    assert result.has_evidence is True
    assert result.top_k == 1
    assert result.query_dimensions == 2
    assert len(result.results) == 1
    evidence = result.results[0]
    assert evidence.chunk_id == first.chunk_id
    assert evidence.score == 1.0
    assert evidence.chunk_index == 0
    assert evidence.source_filename == "book.pdf"
    assert evidence.page_start == 2
    assert evidence.page_end == 3
    assert evidence.heading_path == ("Chapter 1", "Flip-Flops")
    assert evidence.content_kind is ChunkContentKind.PROSE
    assert evidence.char_count == len(first.text)
    assert evidence.text == first.text
    assert evidence.model_dump()["text"] == first.text
    assert not hasattr(index.records[0], "text")


def test_retrieval_ranks_descending_and_applies_top_k() -> None:
    chunks = (
        _chunk("Low score text.", index=0),
        _chunk("Perfect score text.", index=1),
        _chunk("Middle score text.", index=2),
    )
    index = _loaded_index(
        chunks,
        ((0.0, 1.0), (1.0, 0.0), (1.0, 1.0)),
    )

    result = retrieve_chunks((1.0, 0.0), index, top_k=2)

    assert [item.chunk_id for item in result.results] == [
        chunks[1].chunk_id,
        chunks[2].chunk_id,
    ]
    assert result.results[0].score == 1.0
    assert result.results[1].score == pytest.approx(1.0 / math.sqrt(2.0))
    assert result.results[0].score >= result.results[1].score


def test_retrieval_ties_are_deterministic_by_chunk_index_then_chunk_id() -> None:
    chunks = (
        _chunk("First tied text.", index=0),
        _chunk("Second tied text.", index=1),
    )
    index = _loaded_index(chunks, ((1.0, 0.0), (1.0, 0.0)))

    result = retrieve_chunks((1.0, 0.0), index, top_k=2)
    assert [item.chunk_index for item in result.results] == [0, 1]
    assert [item.chunk_id for item in result.results] == [
        chunks[0].chunk_id,
        chunks[1].chunk_id,
    ]

    same_index = (
        _chunk("Tied alpha text.", index=0),
        _chunk("Tied beta text.", index=0),
    )
    tied_index = _loaded_index(same_index, ((1.0, 0.0), (1.0, 0.0)))
    tied = retrieve_chunks((1.0, 0.0), tied_index, top_k=2)
    expected_ids = tuple(sorted(chunk.chunk_id for chunk in same_index))
    assert [item.chunk_id for item in tied.results] == list(expected_ids)
    assert [item.chunk_id for item in retrieve_chunks((1.0, 0.0), tied_index).results] == list(
        expected_ids,
    )


def test_retrieval_minimum_similarity_is_inclusive_and_filters_results() -> None:
    chunks = (
        _chunk("Perfect.", index=0),
        _chunk("Orthogonal.", index=1),
        _chunk("Opposite.", index=2),
    )
    index = _loaded_index(
        chunks,
        ((1.0, 0.0), (0.0, 1.0), (-1.0, 0.0)),
    )

    negative = retrieve_chunks((1.0, 0.0), index, minimum_similarity=0.0)
    assert [item.chunk_id for item in negative.results] == [
        chunks[0].chunk_id,
        chunks[1].chunk_id,
    ]
    assert negative.results[-1].score == 0.0

    exact = retrieve_chunks((1.0, 0.0), index, minimum_similarity=1.0)
    assert [item.chunk_id for item in exact.results] == [chunks[0].chunk_id]

    none = retrieve_chunks((0.0, -1.0), index, minimum_similarity=0.5)
    assert none.status is RetrievalStatus.NO_RELEVANT_RESULTS
    assert none.has_evidence is False
    assert none.results == ()


def test_retrieval_zero_norm_query_reports_insufficient_evidence() -> None:
    chunk = _chunk("Zero query text.", index=0)
    index = _loaded_index((chunk,), ((1.0, 0.0),))

    result = retrieve_chunks((0.0, 0.0), index, minimum_similarity=-1.0)

    assert result.status is RetrievalStatus.INSUFFICIENT_EVIDENCE
    assert result.has_evidence is False
    assert result.results == ()
    assert result.query_dimensions == 2


def test_retrieval_result_distinguishes_all_three_states_by_equality() -> None:
    chunk = _chunk("State text.", index=0)
    index = _loaded_index((chunk,), ((1.0, 0.0),))

    success = retrieve_chunks((1.0, 0.0), index, minimum_similarity=1.0)
    none = retrieve_chunks((0.0, 1.0), index, minimum_similarity=0.5)
    insufficient = retrieve_chunks((0.0, 0.0), index)

    assert success.status is RetrievalStatus.SUCCESS
    assert none.status is RetrievalStatus.NO_RELEVANT_RESULTS
    assert insufficient.status is RetrievalStatus.INSUFFICIENT_EVIDENCE
    assert len({success.status, none.status, insufficient.status}) == 3


@pytest.mark.parametrize(
    ("top_k", "minimum_similarity"),
    [
        pytest.param(0, None, id="top-zero"),
        pytest.param(-1, None, id="top-negative"),
        pytest.param(True, None, id="top-bool"),
        pytest.param(2.0, None, id="top-float"),
        pytest.param(21, None, id="top-exceeds-max-evidence"),
        pytest.param(None, math.nan, id="threshold-nan"),
        pytest.param(None, math.inf, id="threshold-inf"),
        pytest.param(None, -math.inf, id="threshold-negative-inf"),
        pytest.param(None, True, id="threshold-bool"),
        pytest.param(None, 1.1, id="threshold-high"),
        pytest.param(None, -1.1, id="threshold-low"),
    ],
)
def test_retrieval_rejects_invalid_request_parameters(
    top_k: object,
    minimum_similarity: object,
) -> None:
    chunk = _chunk("Parameter validation text.", index=0)
    index = _loaded_index((chunk,), ((1.0, 0.0),))

    with pytest.raises(RetrievalConfigurationError):
        retrieve_chunks(
            (1.0, 0.0),
            index,
            top_k=top_k,  # type: ignore[arg-type]
            minimum_similarity=minimum_similarity,  # type: ignore[arg-type]
        )


def test_retrieval_rejects_invalid_query_vectors_and_dimension_mismatch() -> None:
    chunk = _chunk("Vector validation text.", index=0)
    index = _loaded_index((chunk,), ((1.0, 0.0),))

    with pytest.raises(VectorValidationError):
        retrieve_chunks((), index)
    with pytest.raises(VectorValidationError):
        retrieve_chunks((math.nan, 1.0), index)
    with pytest.raises(VectorDimensionMismatchError) as exc_info:
        retrieve_chunks((1.0, 0.0, 0.0), index)
    assert exc_info.value.expected == 2
    assert exc_info.value.actual == 3


def test_retrieval_rejects_invalid_index_object_and_empty_index() -> None:
    chunk = _chunk("Invalid index text.", index=0)
    index = _loaded_index((chunk,), ((1.0, 0.0),))

    with pytest.raises(RetrievalValidationError):
        retrieve_chunks((1.0, 0.0), object())  # type: ignore[arg-type]
    with pytest.raises(RetrievalValidationError):
        retrieve_chunks((1.0, 0.0), replace(index, chunks=()))
    with pytest.raises(RetrievalValidationError):
        retrieve_chunks((1.0, 0.0), replace(index, records=()))


def test_retrieval_rejects_missing_duplicate_and_incompatible_identity_mapping() -> None:
    chunks = (
        _chunk("First mapped text.", index=0),
        _chunk("Second mapped text.", index=1),
    )
    index = _loaded_index(chunks, ((1.0, 0.0), (0.0, 1.0)))

    with pytest.raises(EmbeddingIndexIncompatibleError, match="record_count mismatch"):
        retrieve_chunks((1.0, 0.0), replace(index, chunks=index.chunks[:1]))
    with pytest.raises(EmbeddingIndexValidationError, match="duplicate chunk_id"):
        retrieve_chunks((1.0, 0.0), replace(index, chunks=(chunks[0], chunks[0])))
    with pytest.raises(EmbeddingIndexValidationError, match="duplicate chunk_id"):
        retrieve_chunks(
            (1.0, 0.0),
            replace(index, records=(index.records[0], index.records[0])),
        )
    with pytest.raises(EmbeddingIndexIncompatibleError, match="index record chunk_id mismatch"):
        retrieve_chunks(
            (1.0, 0.0),
            replace(index, chunks=(chunks[0], _chunk("Replacement.", index=1))),
        )
    with pytest.raises(EmbeddingIndexIncompatibleError, match="heading_path mismatch"):
        altered = index.records[0].model_copy(update={"heading_path": ("Other",)})
        retrieve_chunks(
            (1.0, 0.0),
            replace(index, records=(altered, index.records[1])),
        )
    mismatched_manifest = index.manifest.model_copy(update={"provider": "other-provider"})
    with pytest.raises(EmbeddingIndexIncompatibleError, match="provider mismatch"):
        retrieve_chunks((1.0, 0.0), replace(index, manifest=mismatched_manifest))
