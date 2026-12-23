from __future__ import annotations

import hashlib
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

import pytest

from study_agent.chunking import (
    Chunk,
    ChunkContentKind,
    ChunkSourcePage,
)
from study_agent.chunking.splitter import CHUNKING_VERSION, make_chunk_id
from study_agent.embeddings import (
    EMBEDDING_VERSION,
    EmbeddingBatch,
    EmbeddingConfig,
    EmbeddingConfigurationError,
    EmbeddingInputError,
    EmbeddingProviderError,
    EmbeddingRecord,
    EmbeddingResponseError,
    EmbeddingUsage,
    EmbeddingVector,
    compute_input_sha256,
    embed_chunk_jsonl,
    embed_chunks,
)

_MODEL = "synthetic/embedding-model:free"


@dataclass
class FakeProvider:
    responses: list[object] = field(default_factory=list)
    model_id: str = _MODEL
    provider_name: str = "fake-provider"
    calls: list[tuple[str, ...]] = field(default_factory=list)

    def embed(self, texts: Sequence[str]) -> EmbeddingBatch:
        self.calls.append(tuple(texts))
        outcome = self.responses.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome  # type: ignore[return-value]


class MinimalProvider:
    def __init__(self, responses: list[EmbeddingBatch]) -> None:
        self.responses = responses
        self.calls: list[tuple[str, ...]] = []

    def embed(self, texts: Sequence[str]) -> EmbeddingBatch:
        self.calls.append(tuple(texts))
        return self.responses.pop(0)


class NoNameProvider:
    model_id = _MODEL

    def __init__(self, responses: list[EmbeddingBatch]) -> None:
        self.responses = responses
        self.calls: list[tuple[str, ...]] = []

    def embed(self, texts: Sequence[str]) -> EmbeddingBatch:
        self.calls.append(tuple(texts))
        return self.responses.pop(0)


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
    index: int = 0,
    source_filename: str = "book.pdf",
    content_kind: ChunkContentKind = ChunkContentKind.PROSE,
    page_start: int = 1,
    page_end: int = 1,
    heading_path: tuple[str, ...] = (),
    overlap_chars: int = 0,
) -> Chunk:
    return Chunk(
        chunk_id=make_chunk_id(
            source_filename=source_filename,
            page_start=page_start,
            page_end=page_end,
            first_line_start=1,
            text=text,
            chunking_version=CHUNKING_VERSION,
        ),
        chunk_index=index,
        chunking_version=CHUNKING_VERSION,
        source_filename=source_filename,
        page_start=page_start,
        page_end=page_end,
        text=text,
        char_count=len(text),
        content_kind=content_kind,
        heading_path=heading_path,
        overlap_chars=overlap_chars,
        source_pages=_source_pages(page_start, page_end),
    )


def _config(**overrides: int) -> EmbeddingConfig:
    defaults: dict[str, int] = {
        "batch_size": 10,
        "max_input_chars": 1_000,
        "max_batch_chars": 1_000,
        "max_retries": 0,
    }
    defaults.update(overrides)
    return EmbeddingConfig(**defaults)


def _batch(
    *vectors: Sequence[float],
    indexes: tuple[int, ...] | None = None,
    model: str = _MODEL,
    dimensions: int | None = None,
    usage: EmbeddingUsage | None = None,
) -> EmbeddingBatch:
    vector_models = tuple(EmbeddingVector(vector) for vector in vectors)
    resolved_dimensions = dimensions if dimensions is not None else len(vector_models[0].root)
    resolved_indexes = indexes if indexes is not None else tuple(range(len(vector_models)))
    return EmbeddingBatch(
        returned_model=model,
        dimensions=resolved_dimensions,
        vectors=vector_models,
        indexes=resolved_indexes,
        usage=usage,
    )


def _write_chunk_file(path: Path, chunks: Sequence[Chunk]) -> Path:
    path.write_text(
        "\n".join(chunk.model_dump_json() for chunk in chunks) + "\n",
        encoding="utf-8",
    )
    return path


def test_embed_chunk_jsonl_reads_validated_file_and_maps_records(tmp_path: Path) -> None:
    chunks = (_chunk("First file chunk.", index=0), _chunk("Second file chunk.", index=1))
    path = _write_chunk_file(tmp_path / "book.chunks.jsonl", chunks)
    response = _batch([0.1, 0.2], [0.3, 0.4])
    provider = FakeProvider(responses=[response])

    records = embed_chunk_jsonl(path, provider, config=_config())

    assert isinstance(records, tuple)
    assert [record.chunk_id for record in records] == [chunk.chunk_id for chunk in chunks]
    assert [record.vector.root for record in records] == [(0.1, 0.2), (0.3, 0.4)]
    assert provider.calls == [("First file chunk.", "Second file chunk.")]
    assert path.exists()


def test_embed_chunks_single_batch_populates_all_record_fields() -> None:
    text = "متن نمونه ۱۲۳"
    chunk = _chunk(
        text,
        index=4,
        source_filename="synthetic-source.pdf",
        content_kind=ChunkContentKind.MIXED,
        page_start=2,
        page_end=3,
        heading_path=("1 Introduction", "1.2 Detail"),
        overlap_chars=3,
    )
    response = _batch(
        [0.25, -1.5, 3.75],
        usage=EmbeddingUsage(prompt_tokens=5, total_tokens=5),
    )
    provider = FakeProvider(responses=[response])

    records = embed_chunks([chunk], provider, config=_config())

    assert len(records) == 1
    record = records[0]
    expected = EmbeddingRecord(
        embedding_version=EMBEDDING_VERSION,
        provider="fake-provider",
        requested_model=_MODEL,
        returned_model=_MODEL,
        dimensions=3,
        chunk_id=chunk.chunk_id,
        chunk_index=4,
        chunking_version=CHUNKING_VERSION,
        source_filename="synthetic-source.pdf",
        page_start=2,
        page_end=3,
        content_kind=ChunkContentKind.MIXED,
        heading_path=("1 Introduction", "1.2 Detail"),
        overlap_chars=3,
        chunk_char_count=len(text),
        input_chars=len(text),
        input_sha256=compute_input_sha256(text),
        vector=EmbeddingVector([0.25, -1.5, 3.75]),
    )
    assert record == expected
    assert record.embedding_version == "1"
    assert record.input_sha256 == hashlib.sha256(text.encode("utf-8")).hexdigest()
    assert record.input_chars == len(text)
    assert provider.calls == [(text,)]


def test_embed_chunks_preserves_exact_text_without_normalization() -> None:
    text = "  متن فارسی\n\nLine 2  "
    chunk = _chunk(text)
    provider = FakeProvider(responses=[_batch([0.5, -0.5])])

    records = embed_chunks([chunk], provider, config=_config())

    assert provider.calls == [(text,)]
    assert records[0].input_chars == len(text)
    assert records[0].input_sha256 == compute_input_sha256(text)
    assert records[0].input_sha256 == hashlib.sha256(text.encode("utf-8")).hexdigest()
    assert records[0].input_sha256 != compute_input_sha256(text.strip())
    assert records[0].input_chars != len(text.encode("utf-8"))


def test_embed_chunks_maps_vectors_by_response_index_not_position() -> None:
    chunks = (
        _chunk("first", index=0),
        _chunk("second", index=1),
        _chunk("third", index=2),
    )
    response = _batch(
        [0.5, 0.6],
        [0.1, 0.2],
        [0.3, 0.4],
        indexes=(2, 0, 1),
    )
    provider = FakeProvider(responses=[response])

    records = embed_chunks(chunks, provider, config=_config())

    assert [record.chunk_id for record in records] == [chunk.chunk_id for chunk in chunks]
    assert [record.vector.root for record in records] == [
        (0.1, 0.2),
        (0.3, 0.4),
        (0.5, 0.6),
    ]
    assert provider.calls == [("first", "second", "third")]


def test_embed_chunks_plans_multiple_batches_and_preserves_order() -> None:
    chunks = tuple(_chunk(f"chunk-{index}", index=index) for index in range(5))
    responses = [
        _batch([0.2, 0.2], [0.1, 0.1], indexes=(1, 0)),
        _batch([0.3, 0.3], [0.4, 0.4]),
        _batch([0.5, 0.5]),
    ]
    provider = FakeProvider(responses=responses)

    records = embed_chunks(chunks, provider, config=_config(batch_size=2))

    assert provider.calls == [
        ("chunk-0", "chunk-1"),
        ("chunk-2", "chunk-3"),
        ("chunk-4",),
    ]
    assert [record.chunk_index for record in records] == [0, 1, 2, 3, 4]
    assert [record.vector.root for record in records] == [
        (0.1, 0.1),
        (0.2, 0.2),
        (0.3, 0.3),
        (0.4, 0.4),
        (0.5, 0.5),
    ]
    assert len(records) == len(chunks)


def test_embed_chunks_does_not_store_chunk_text_in_records() -> None:
    secret = "UNIQUE_SYNTHETIC_CHUNK_TEXT_SECRET"
    chunk = _chunk(secret)
    provider = FakeProvider(responses=[_batch([0.1, 0.2])])

    records = embed_chunks([chunk], provider, config=_config())

    serialized = records[0].model_dump_json()
    assert secret not in serialized
    assert "text" not in records[0].model_dump()
    assert "text" not in EmbeddingRecord.model_fields


def test_embed_chunks_rejects_returned_model_mismatch() -> None:
    chunk = _chunk("Model check.")
    provider = FakeProvider(responses=[_batch([0.1, 0.2], model="other/model")])

    with pytest.raises(
        EmbeddingResponseError,
        match="returned model does not match requested model",
    ):
        embed_chunks([chunk], provider, config=_config())

    assert provider.calls == [("Model check.",)]


def test_embed_chunks_rejects_returned_model_mismatch_in_later_batch() -> None:
    chunks = (_chunk("first", index=0), _chunk("second", index=1))
    provider = FakeProvider(
        responses=[
            _batch([0.1, 0.2]),
            _batch([0.3, 0.4], model="other/model"),
        ],
    )

    with pytest.raises(
        EmbeddingResponseError,
        match="batch 2 returned model does not match requested model",
    ):
        embed_chunks(chunks, provider, config=_config(batch_size=1))

    assert provider.calls == [("first",), ("second",)]


def test_embed_chunks_rejects_dimension_mismatch_within_batch() -> None:
    chunks = (_chunk("first", index=0), _chunk("second", index=1))
    malformed = EmbeddingBatch.model_construct(
        returned_model=_MODEL,
        dimensions=2,
        vectors=(
            EmbeddingVector([0.1, 0.2]),
            EmbeddingVector([0.3, 0.4, 0.5]),
        ),
        indexes=(0, 1),
        usage=None,
    )
    provider = FakeProvider(responses=[malformed])

    with pytest.raises(
        EmbeddingResponseError,
        match="all vectors must match dimensions",
    ):
        embed_chunks(chunks, provider, config=_config())


def test_embed_chunks_rejects_dimension_mismatch_across_batches() -> None:
    chunks = (_chunk("first", index=0), _chunk("second", index=1))
    provider = FakeProvider(
        responses=[
            _batch([0.1, 0.2]),
            _batch([0.3, 0.4, 0.5]),
        ],
    )

    with pytest.raises(
        EmbeddingResponseError,
        match="batch 2 dimensions 3 do not match previous dimensions 2",
    ):
        embed_chunks(chunks, provider, config=_config(batch_size=1))


def test_embed_chunks_rejects_non_batch_provider_response() -> None:
    provider = FakeProvider(responses=[object()])

    with pytest.raises(EmbeddingResponseError, match="must be an EmbeddingBatch"):
        embed_chunks([_chunk("Synthetic.")], provider, config=_config())


@pytest.mark.parametrize(
    ("indexes", "match"),
    [
        pytest.param((0, 0), "indexes must be unique", id="duplicate"),
        pytest.param((0, 2), "less than the vector count", id="out-of-range"),
        pytest.param((-1, 1), "must be nonnegative", id="negative"),
        pytest.param((True, 1), "valid integer", id="non-integer"),
        pytest.param((), "at least 1 item", id="missing-indexes"),
    ],
)
def test_embed_chunks_rejects_invalid_response_indexes(
    indexes: tuple[object, ...],
    match: str,
) -> None:
    chunks = (_chunk("first", index=0), _chunk("second", index=1))
    malformed = EmbeddingBatch.model_construct(
        returned_model=_MODEL,
        dimensions=2,
        vectors=(
            EmbeddingVector([0.1, 0.2]),
            EmbeddingVector([0.3, 0.4]),
        ),
        indexes=indexes,
        usage=None,
    )
    provider = FakeProvider(responses=[malformed])

    with pytest.raises(EmbeddingResponseError, match=match):
        embed_chunks(chunks, provider, config=_config())


def test_embed_chunks_rejects_missing_response_embeddings() -> None:
    chunks = (_chunk("first", index=0), _chunk("second", index=1))
    provider = FakeProvider(responses=[_batch([0.1, 0.2])])

    with pytest.raises(
        EmbeddingResponseError,
        match="expected 2 embeddings but received 1",
    ):
        embed_chunks(chunks, provider, config=_config())


def test_embed_chunks_rejects_empty_chunk_sequence_without_calling_provider() -> None:
    provider = FakeProvider()

    with pytest.raises(EmbeddingInputError, match="at least one chunk"):
        embed_chunks((), provider, config=_config())

    assert provider.calls == []


def test_embed_chunk_jsonl_rejects_empty_file_without_calling_provider(
    tmp_path: Path,
) -> None:
    path = tmp_path / "empty.chunks.jsonl"
    path.write_text("", encoding="utf-8")
    provider = FakeProvider()

    with pytest.raises(EmbeddingInputError, match="no chunk records") as exc_info:
        embed_chunk_jsonl(path, provider, config=_config())

    assert exc_info.value.path == path
    assert provider.calls == []


def test_embed_chunks_rejects_invalid_chunk_item_without_calling_provider() -> None:
    provider = FakeProvider()

    with pytest.raises(EmbeddingInputError, match="must be a Chunk"):
        embed_chunks([object()], provider, config=_config())  # type: ignore[list-item]

    assert provider.calls == []


def test_embed_chunks_propagates_existing_embedding_error() -> None:
    provider_error = EmbeddingProviderError("rate limited", status_code=429)
    provider = FakeProvider(responses=[provider_error])

    with pytest.raises(EmbeddingProviderError) as exc_info:
        embed_chunks([_chunk("Provider error.")], provider, config=_config())

    assert exc_info.value is provider_error
    assert provider.calls == [("Provider error.",)]


def test_embed_chunks_wraps_unexpected_provider_exception_safely() -> None:
    secret = "UNEXPECTED_PROVIDER_EXCEPTION_SECRET"
    cause = ValueError(secret)
    provider = FakeProvider(responses=[cause])

    with pytest.raises(EmbeddingProviderError, match=r"provider failure \(ValueError\)") as exc:
        embed_chunks([_chunk("Synthetic chunk.")], provider, config=_config())

    error = exc.value
    assert error.__cause__ is cause
    assert error.status_code is None
    assert secret not in str(error)


def test_embed_chunks_requires_provider_name_when_provider_has_no_metadata() -> None:
    provider = NoNameProvider([_batch([0.5, 0.5])])

    with pytest.raises(
        EmbeddingConfigurationError,
        match="must expose a provider_name",
    ):
        embed_chunks([_chunk("Missing provider name.")], provider, config=_config())

    assert provider.calls == []


def test_embed_chunks_accepts_explicit_provider_name_without_provider_metadata() -> None:
    provider = NoNameProvider([_batch([0.5, 0.5])])

    records = embed_chunks(
        [_chunk("Explicit provider name.")],
        provider,
        config=_config(),
        provider_name="custom-provider",
    )

    assert records[0].provider == "custom-provider"
    assert records[0].requested_model == _MODEL
    assert records[0].returned_model == _MODEL
    assert provider.calls == [("Explicit provider name.",)]


def test_embed_chunks_rejects_conflicting_explicit_provider_name_before_embedding() -> None:
    provider = FakeProvider(responses=[_batch([0.5, 0.5])])

    with pytest.raises(
        EmbeddingConfigurationError,
        match="provider_name must match provider metadata",
    ):
        embed_chunks(
            [_chunk("Conflicting provider name.")],
            provider,
            config=_config(),
            provider_name="other-provider",
        )

    assert provider.calls == []


def test_embed_chunks_accepts_matching_explicit_provider_name() -> None:
    provider = FakeProvider(responses=[_batch([0.5, 0.5])])

    records = embed_chunks(
        [_chunk("Matching provider name.")],
        provider,
        config=_config(),
        provider_name="fake-provider",
    )

    assert records[0].provider == "fake-provider"
    assert provider.calls == [("Matching provider name.",)]


def test_embed_chunks_accepts_explicit_metadata_without_provider_attributes() -> None:
    selected_model = "selected/embedding-model:free"
    provider = MinimalProvider([_batch([0.5, 0.5], model=selected_model)])

    records = embed_chunks(
        [_chunk("Explicit metadata.")],
        provider,
        config=_config(),
        requested_model=selected_model,
        provider_name="custom-provider",
    )

    assert records[0].provider == "custom-provider"
    assert records[0].requested_model == selected_model
    assert records[0].returned_model == selected_model


def test_embed_chunks_rejects_conflicting_explicit_model_metadata() -> None:
    provider = FakeProvider()

    with pytest.raises(
        EmbeddingConfigurationError,
        match="requested model must match provider model_id",
    ):
        embed_chunks(
            [_chunk("Conflicting metadata.")],
            provider,
            config=_config(),
            requested_model="other/model",
        )

    assert provider.calls == []


def test_embed_chunks_does_not_mutate_chunks_or_provider_response() -> None:
    chunks = (_chunk("first secret text", index=0), _chunk("second secret text", index=1))
    response = _batch([0.4, 0.5], [0.1, 0.2], indexes=(1, 0))
    provider = FakeProvider(responses=[response])
    chunk_dumps_before = [chunk.model_dump_json() for chunk in chunks]
    chunk_text_before = [chunk.text for chunk in chunks]
    response_before = response.model_dump_json()

    records = embed_chunks(chunks, provider, config=_config())

    assert [record.vector.root for record in records] == [(0.1, 0.2), (0.4, 0.5)]
    assert [chunk.model_dump_json() for chunk in chunks] == chunk_dumps_before
    assert [chunk.text for chunk in chunks] == chunk_text_before
    assert response.model_dump_json() == response_before
    assert provider.calls == [("first secret text", "second secret text")]
