from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

import pytest

import study_agent.embeddings.pipeline as pipeline_module
from study_agent.chunking import Chunk, ChunkContentKind, ChunkSourcePage
from study_agent.chunking.splitter import CHUNKING_VERSION, make_chunk_id
from study_agent.embeddings import (
    EMBEDDING_VERSION,
    EmbeddingBatch,
    EmbeddingCheckpoint,
    EmbeddingConfig,
    EmbeddingPersistenceError,
    EmbeddingProviderError,
    EmbeddingRecord,
    EmbeddingResponseError,
    EmbeddingRun,
    EmbeddingsOutputExistsError,
    EmbeddingVector,
    checkpoint_path_for,
    compute_input_sha256,
    default_embeddings_output_path,
    read_embedding_records,
    run_embedding_pipeline,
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
        if not self.responses:
            raise AssertionError("unexpected provider request")
        outcome = self.responses.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome  # type: ignore[return-value]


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
        "batch_size": 2,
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
) -> EmbeddingBatch:
    vector_models = tuple(EmbeddingVector(vector) for vector in vectors)
    resolved_indexes = indexes if indexes is not None else tuple(range(len(vector_models)))
    return EmbeddingBatch(
        returned_model=model,
        dimensions=len(vector_models[0].root),
        vectors=vector_models,
        indexes=resolved_indexes,
    )


def _write_chunk_file(path: Path, chunks: Sequence[Chunk]) -> Path:
    path.write_text(
        "\n".join(chunk.model_dump_json() for chunk in chunks) + "\n",
        encoding="utf-8",
    )
    return path


def _record_for_chunk(
    chunk: Chunk,
    vector: tuple[float, ...] = (0.1, 0.2),
    *,
    provider: str = "fake-provider",
    requested_model: str = _MODEL,
    returned_model: str = _MODEL,
    embedding_version: str = EMBEDDING_VERSION,
) -> EmbeddingRecord:
    return EmbeddingRecord(
        embedding_version=embedding_version,
        provider=provider,
        requested_model=requested_model,
        returned_model=returned_model,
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
        vector=EmbeddingVector(vector),
    )


def _write_checkpoint(path: Path, records: Sequence[EmbeddingRecord]) -> None:
    with EmbeddingCheckpoint.create(path) as writer:
        if records:
            writer.append_batch(records)


def test_fresh_pipeline_writes_custom_output_and_preserves_chunk_order(
    tmp_path: Path,
) -> None:
    chunks = (
        _chunk("Text zero.", index=0),
        _chunk("Text one.", index=1),
        _chunk("Text two.", index=2),
    )
    input_path = _write_chunk_file(tmp_path / "book.chunks.jsonl", chunks)
    output_path = tmp_path / "indexes" / "custom-book.embeddings.jsonl"
    provider = FakeProvider(
        responses=[
            _batch([0.2, 0.2], [0.1, 0.1], indexes=(1, 0)),
            _batch([0.3, 0.3]),
        ],
    )

    result = run_embedding_pipeline(
        input_path,
        provider,
        output_path=output_path,
        config=_config(),
    )

    assert isinstance(result, EmbeddingRun)
    assert result.input_path == input_path
    assert result.output_path == output_path
    assert result.total_chunks == 3
    assert result.newly_embedded_chunks == 3
    assert result.resumed_chunks == 0
    assert result.request_count == 2
    assert result.provider == "fake-provider"
    assert result.requested_model == _MODEL
    assert result.returned_model == _MODEL
    assert result.dimensions == 2
    assert provider.calls == [("Text zero.", "Text one."), ("Text two.",)]
    assert not checkpoint_path_for(output_path).exists()
    records = read_embedding_records(output_path)
    assert [record.chunk_id for record in records] == [chunk.chunk_id for chunk in chunks]
    assert [record.vector.root for record in records] == [
        (0.1, 0.1),
        (0.2, 0.2),
        (0.3, 0.3),
    ]
    assert [record.chunk_index for record in records] == [0, 1, 2]


def test_default_output_path_is_derived_from_input_filename(tmp_path: Path) -> None:
    chunk = _chunk("Default path text.", index=0)
    input_path = _write_chunk_file(tmp_path / "source.chunks.jsonl", (chunk,))
    output_dir = tmp_path / "indexes"
    provider = FakeProvider(responses=[_batch([0.5, 0.5])])

    result = run_embedding_pipeline(
        input_path,
        provider,
        output_dir=output_dir,
        config=_config(),
    )

    expected = output_dir / "source.embeddings.jsonl"
    assert result.output_path == expected
    assert result.output_path == default_embeddings_output_path(
        input_path,
        output_dir=output_dir,
    )
    assert expected.is_file()
    assert not checkpoint_path_for(expected).exists()


def test_existing_final_output_is_rejected_without_modification(tmp_path: Path) -> None:
    input_path = _write_chunk_file(tmp_path / "book.chunks.jsonl", (_chunk("Text.", index=0),))
    output_path = tmp_path / "book.embeddings.jsonl"
    output_path.write_text("KEEP EXISTING OUTPUT\n", encoding="utf-8")
    provider = FakeProvider()

    with pytest.raises(EmbeddingsOutputExistsError) as exc_info:
        run_embedding_pipeline(
            input_path,
            provider,
            output_path=output_path,
            config=_config(),
        )

    assert exc_info.value.path == output_path
    assert output_path.read_text(encoding="utf-8") == "KEEP EXISTING OUTPUT\n"
    assert not checkpoint_path_for(output_path).exists()
    assert provider.calls == []


def test_existing_checkpoint_is_rejected_when_resume_is_false(tmp_path: Path) -> None:
    chunk = _chunk("Existing checkpoint.", index=0)
    input_path = _write_chunk_file(tmp_path / "book.chunks.jsonl", (chunk,))
    output_path = tmp_path / "book.embeddings.jsonl"
    checkpoint = checkpoint_path_for(output_path)
    _write_checkpoint(checkpoint, (_record_for_chunk(chunk),))
    before = checkpoint.read_bytes()
    provider = FakeProvider()

    with pytest.raises(EmbeddingPersistenceError, match="already exists"):
        run_embedding_pipeline(
            input_path,
            provider,
            output_path=output_path,
            resume=False,
            config=_config(),
        )

    assert checkpoint.read_bytes() == before
    assert not output_path.exists()
    assert provider.calls == []


def test_resume_without_existing_checkpoint_fails_clearly(tmp_path: Path) -> None:
    input_path = _write_chunk_file(tmp_path / "book.chunks.jsonl", (_chunk("Text.", index=0),))
    output_path = tmp_path / "book.embeddings.jsonl"
    provider = FakeProvider()

    with pytest.raises(EmbeddingPersistenceError, match="cannot resume"):
        run_embedding_pipeline(
            input_path,
            provider,
            output_path=output_path,
            resume=True,
            config=_config(),
        )

    assert not checkpoint_path_for(output_path).exists()
    assert not output_path.exists()
    assert provider.calls == []


def test_resume_embeds_only_pending_chunks_and_preserves_input_order(
    tmp_path: Path,
) -> None:
    chunks = tuple(_chunk(f"Chunk text {index}.", index=index) for index in range(5))
    input_path = _write_chunk_file(tmp_path / "book.chunks.jsonl", chunks)
    output_path = tmp_path / "book.embeddings.jsonl"
    checkpoint = checkpoint_path_for(output_path)
    prefix = (
        _record_for_chunk(chunks[0], (0.1, 0.1)),
        _record_for_chunk(chunks[1], (0.2, 0.2)),
    )
    _write_checkpoint(checkpoint, prefix)
    prefix_bytes = checkpoint.read_bytes()
    provider = FakeProvider(
        responses=[
            _batch([0.4, 0.4], [0.3, 0.3], indexes=(1, 0)),
            _batch([0.5, 0.5]),
        ],
    )

    result = run_embedding_pipeline(
        input_path,
        provider,
        output_path=output_path,
        resume=True,
        config=_config(batch_size=2),
    )

    assert result.total_chunks == 5
    assert result.resumed_chunks == 2
    assert result.newly_embedded_chunks == 3
    assert result.request_count == 2
    assert result.dimensions == 2
    assert provider.calls == [
        (chunks[2].text, chunks[3].text),
        (chunks[4].text,),
    ]
    output_bytes = output_path.read_bytes()
    assert output_bytes.startswith(prefix_bytes)
    records = read_embedding_records(output_path)
    assert [record.chunk_id for record in records] == [chunk.chunk_id for chunk in chunks]
    assert [record.vector.root for record in records] == [
        (0.1, 0.1),
        (0.2, 0.2),
        (0.3, 0.3),
        (0.4, 0.4),
        (0.5, 0.5),
    ]
    assert not checkpoint.exists()


def test_resume_rejects_corrupted_checkpoint_without_changes(tmp_path: Path) -> None:
    chunk = _chunk("Corrupted checkpoint.", index=0)
    input_path = _write_chunk_file(tmp_path / "book.chunks.jsonl", (chunk,))
    output_path = tmp_path / "book.embeddings.jsonl"
    checkpoint = checkpoint_path_for(output_path)
    checkpoint.write_text(
        _record_for_chunk(chunk).model_dump_json() + '\n{"chunk_id": "incomplete',
        encoding="utf-8",
    )
    before = checkpoint.read_bytes()
    provider = FakeProvider()

    with pytest.raises(
        EmbeddingPersistenceError,
        match="line 2 is not a valid embedding record",
    ):
        run_embedding_pipeline(
            input_path,
            provider,
            output_path=output_path,
            resume=True,
            config=_config(),
        )

    assert checkpoint.read_bytes() == before
    assert not output_path.exists()
    assert provider.calls == []


def test_resume_rejects_unknown_chunk_ids(tmp_path: Path) -> None:
    input_chunks = (_chunk("Input chunk.", index=0),)
    input_path = _write_chunk_file(tmp_path / "book.chunks.jsonl", input_chunks)
    output_path = tmp_path / "book.embeddings.jsonl"
    checkpoint = checkpoint_path_for(output_path)
    orphan = _chunk("Orphan chunk.", index=99)
    _write_checkpoint(checkpoint, (_record_for_chunk(orphan),))
    before = checkpoint.read_bytes()
    provider = FakeProvider()

    with pytest.raises(
        EmbeddingPersistenceError,
        match="not present in the input",
    ):
        run_embedding_pipeline(
            input_path,
            provider,
            output_path=output_path,
            resume=True,
            config=_config(),
        )

    assert checkpoint.read_bytes() == before
    assert not output_path.exists()
    assert provider.calls == []


def test_resume_rejects_changed_chunk_text_via_unknown_chunk_id(tmp_path: Path) -> None:
    old_chunk = _chunk("Original text.", index=0)
    new_chunk = _chunk("Changed text.", index=0)
    input_path = _write_chunk_file(tmp_path / "book.chunks.jsonl", (new_chunk,))
    output_path = tmp_path / "book.embeddings.jsonl"
    checkpoint = checkpoint_path_for(output_path)
    _write_checkpoint(checkpoint, (_record_for_chunk(old_chunk),))
    before = checkpoint.read_bytes()
    provider = FakeProvider()

    with pytest.raises(
        EmbeddingPersistenceError,
        match="not present in the input",
    ):
        run_embedding_pipeline(
            input_path,
            provider,
            output_path=output_path,
            resume=True,
            config=_config(),
        )

    assert checkpoint.read_bytes() == before
    assert provider.calls == []


def test_resume_rejects_input_sha256_mismatch_for_same_chunk_id(tmp_path: Path) -> None:
    chunk = _chunk("Hash mismatch text.", index=0)
    input_path = _write_chunk_file(tmp_path / "book.chunks.jsonl", (chunk,))
    output_path = tmp_path / "book.embeddings.jsonl"
    checkpoint = checkpoint_path_for(output_path)
    record = _record_for_chunk(chunk).model_copy(update={"input_sha256": "0" * 64})
    _write_checkpoint(checkpoint, (record,))
    before = checkpoint.read_bytes()
    provider = FakeProvider()

    with pytest.raises(
        EmbeddingPersistenceError,
        match="mismatched input_sha256",
    ):
        run_embedding_pipeline(
            input_path,
            provider,
            output_path=output_path,
            resume=True,
            config=_config(),
        )

    assert checkpoint.read_bytes() == before
    assert provider.calls == []


@pytest.mark.parametrize(
    ("field_name", "update"),
    [
        pytest.param("chunk_index", {"chunk_index": 5}, id="chunk-index"),
        pytest.param("chunking_version", {"chunking_version": "2"}, id="chunking-version"),
        pytest.param("source_filename", {"source_filename": "other.pdf"}, id="source-filename"),
        pytest.param("page_start", {"page_start": 2}, id="page-start"),
        pytest.param("page_end", {"page_end": 3}, id="page-end"),
        pytest.param("content_kind", {"content_kind": ChunkContentKind.CODE}, id="content-kind"),
        pytest.param("heading_path", {"heading_path": ("Other heading",)}, id="heading-path"),
        pytest.param("overlap_chars", {"overlap_chars": 1}, id="overlap-chars"),
        pytest.param("chunk_char_count", {"chunk_char_count": 100}, id="chunk-char-count"),
        pytest.param("input_chars", {"input_chars": 100}, id="input-chars"),
    ],
)
def test_resume_rejects_changed_provenance(
    tmp_path: Path,
    field_name: str,
    update: dict[str, object],
) -> None:
    chunk = _chunk(
        "Provenance text.",
        index=0,
        page_start=1,
        page_end=2,
        heading_path=("Original heading",),
    )
    input_path = _write_chunk_file(tmp_path / "book.chunks.jsonl", (chunk,))
    output_path = tmp_path / "book.embeddings.jsonl"
    checkpoint = checkpoint_path_for(output_path)
    record = _record_for_chunk(chunk).model_copy(update=update)
    _write_checkpoint(checkpoint, (record,))
    before = checkpoint.read_bytes()
    provider = FakeProvider()

    with pytest.raises(EmbeddingPersistenceError, match=f"mismatched {field_name}"):
        run_embedding_pipeline(
            input_path,
            provider,
            output_path=output_path,
            resume=True,
            config=_config(),
        )

    assert checkpoint.read_bytes() == before
    assert provider.calls == []


@pytest.mark.parametrize(
    ("update", "match"),
    [
        pytest.param({"provider": "other-provider"}, "mismatched provider", id="provider"),
        pytest.param(
            {"requested_model": "other/model"},
            "mismatched requested_model",
            id="requested-model",
        ),
        pytest.param(
            {"embedding_version": "0"},
            "unsupported embedding_version",
            id="embedding-version",
        ),
    ],
)
def test_resume_rejects_changed_model_provider_or_version(
    tmp_path: Path,
    update: dict[str, object],
    match: str,
) -> None:
    chunk = _chunk("Identity text.", index=0)
    input_path = _write_chunk_file(tmp_path / "book.chunks.jsonl", (chunk,))
    output_path = tmp_path / "book.embeddings.jsonl"
    checkpoint = checkpoint_path_for(output_path)
    record = _record_for_chunk(chunk).model_copy(update=update)
    _write_checkpoint(checkpoint, (record,))
    before = checkpoint.read_bytes()
    provider = FakeProvider()

    with pytest.raises(EmbeddingPersistenceError, match=match):
        run_embedding_pipeline(
            input_path,
            provider,
            output_path=output_path,
            resume=True,
            config=_config(),
        )

    assert checkpoint.read_bytes() == before
    assert provider.calls == []


def test_resume_rejects_inconsistent_checkpoint_returned_models(tmp_path: Path) -> None:
    chunks = (
        _chunk("First chunk.", index=0),
        _chunk("Second chunk.", index=1),
    )
    input_path = _write_chunk_file(tmp_path / "book.chunks.jsonl", chunks)
    output_path = tmp_path / "book.embeddings.jsonl"
    checkpoint = checkpoint_path_for(output_path)
    _write_checkpoint(
        checkpoint,
        (
            _record_for_chunk(chunks[0], requested_model=_MODEL, returned_model="returned/first"),
            _record_for_chunk(chunks[1], requested_model=_MODEL, returned_model="returned/second"),
        ),
    )
    before = checkpoint.read_bytes()
    provider = FakeProvider()

    with pytest.raises(EmbeddingPersistenceError, match="mismatched returned_model"):
        run_embedding_pipeline(
            input_path,
            provider,
            output_path=output_path,
            resume=True,
            config=_config(),
        )

    assert checkpoint.read_bytes() == before
    assert provider.calls == []


def test_resume_rejects_current_provider_identity_change(tmp_path: Path) -> None:
    chunk = _chunk("Identity text.", index=0)
    input_path = _write_chunk_file(tmp_path / "book.chunks.jsonl", (chunk,))
    output_path = tmp_path / "book.embeddings.jsonl"
    checkpoint = checkpoint_path_for(output_path)
    _write_checkpoint(checkpoint, (_record_for_chunk(chunk),))
    before = checkpoint.read_bytes()
    provider = FakeProvider(provider_name="different-provider")

    with pytest.raises(EmbeddingPersistenceError, match="mismatched provider"):
        run_embedding_pipeline(
            input_path,
            provider,
            output_path=output_path,
            resume=True,
            config=_config(),
        )

    assert checkpoint.read_bytes() == before
    assert provider.calls == []


def test_resume_rejects_inconsistent_checkpoint_dimensions(tmp_path: Path) -> None:
    chunks = (
        _chunk("First chunk.", index=0),
        _chunk("Second chunk.", index=1),
    )
    input_path = _write_chunk_file(tmp_path / "book.chunks.jsonl", chunks)
    output_path = tmp_path / "book.embeddings.jsonl"
    checkpoint = checkpoint_path_for(output_path)
    _write_checkpoint(
        checkpoint,
        (
            _record_for_chunk(chunks[0], (0.1, 0.2)),
            _record_for_chunk(chunks[1], (0.1, 0.2, 0.3)),
        ),
    )
    before = checkpoint.read_bytes()
    provider = FakeProvider()

    with pytest.raises(
        EmbeddingPersistenceError,
        match="inconsistent dimensions",
    ):
        run_embedding_pipeline(
            input_path,
            provider,
            output_path=output_path,
            resume=True,
            config=_config(),
        )

    assert checkpoint.read_bytes() == before
    assert provider.calls == []


def test_resume_rejects_new_batch_dimension_mismatch_without_appending(
    tmp_path: Path,
) -> None:
    chunks = (
        _chunk("First chunk.", index=0),
        _chunk("Second chunk.", index=1),
    )
    input_path = _write_chunk_file(tmp_path / "book.chunks.jsonl", chunks)
    output_path = tmp_path / "book.embeddings.jsonl"
    checkpoint = checkpoint_path_for(output_path)
    _write_checkpoint(checkpoint, (_record_for_chunk(chunks[0], (0.1, 0.2)),))
    before = checkpoint.read_bytes()
    provider = FakeProvider(responses=[_batch([0.3, 0.4, 0.5])])

    with pytest.raises(
        EmbeddingResponseError,
        match="dimensions 3 do not match previous dimensions 2",
    ):
        run_embedding_pipeline(
            input_path,
            provider,
            output_path=output_path,
            resume=True,
            config=_config(),
        )

    assert checkpoint.read_bytes() == before
    assert not output_path.exists()
    assert provider.calls == [("Second chunk.",)]


def test_resume_rejects_new_batch_model_mismatch_without_appending(
    tmp_path: Path,
) -> None:
    chunks = (
        _chunk("First chunk.", index=0),
        _chunk("Second chunk.", index=1),
    )
    input_path = _write_chunk_file(tmp_path / "book.chunks.jsonl", chunks)
    output_path = tmp_path / "book.embeddings.jsonl"
    checkpoint = checkpoint_path_for(output_path)
    _write_checkpoint(checkpoint, (_record_for_chunk(chunks[0]),))
    before = checkpoint.read_bytes()
    provider = FakeProvider(responses=[_batch([0.3, 0.4], model="other/model")])

    with pytest.raises(
        EmbeddingResponseError,
        match="returned model does not match requested model",
    ):
        run_embedding_pipeline(
            input_path,
            provider,
            output_path=output_path,
            resume=True,
            config=_config(),
        )

    assert checkpoint.read_bytes() == before
    assert not output_path.exists()
    assert provider.calls == [("Second chunk.",)]


def test_already_complete_checkpoint_publishes_without_provider_requests(
    tmp_path: Path,
) -> None:
    chunks = tuple(_chunk(f"Complete chunk {index}.", index=index) for index in range(3))
    input_path = _write_chunk_file(tmp_path / "book.chunks.jsonl", chunks)
    output_path = tmp_path / "book.embeddings.jsonl"
    checkpoint = checkpoint_path_for(output_path)
    records = tuple(
        _record_for_chunk(
            chunk,
            (float(index), float(index) + 0.5),
        )
        for index, chunk in enumerate(chunks)
    )
    _write_checkpoint(checkpoint, records)
    before = checkpoint.read_bytes()
    provider = FakeProvider()

    result = run_embedding_pipeline(
        input_path,
        provider,
        output_path=output_path,
        resume=True,
        config=_config(),
    )

    assert result.total_chunks == 3
    assert result.resumed_chunks == 3
    assert result.newly_embedded_chunks == 0
    assert result.request_count == 0
    assert result.dimensions == 2
    assert provider.calls == []
    assert output_path.read_bytes() == before
    assert not checkpoint.exists()
    assert read_embedding_records(output_path) == records


def test_provider_failure_preserves_valid_checkpoint_for_resume(tmp_path: Path) -> None:
    secret_zero = "SECRET_CHUNK_TEXT_ZERO_123"
    secret_one = "SECRET_CHUNK_TEXT_ONE_456"
    chunks = (
        _chunk(secret_zero, index=0),
        _chunk(secret_one, index=1),
        _chunk("Third chunk text.", index=2),
        _chunk("Fourth chunk text.", index=3),
    )
    input_path = _write_chunk_file(tmp_path / "book.chunks.jsonl", chunks)
    output_path = tmp_path / "book.embeddings.jsonl"
    checkpoint = checkpoint_path_for(output_path)
    failure = EmbeddingProviderError("synthetic provider failure", status_code=503)
    provider = FakeProvider(
        responses=[
            _batch([0.1, 0.2], [0.3, 0.4]),
            failure,
        ],
    )

    with pytest.raises(EmbeddingProviderError) as exc_info:
        run_embedding_pipeline(
            input_path,
            provider,
            output_path=output_path,
            config=_config(),
        )

    assert exc_info.value is failure
    assert provider.calls == [
        (secret_zero, secret_one),
        ("Third chunk text.", "Fourth chunk text."),
    ]
    assert checkpoint.is_file()
    assert not output_path.exists()
    checkpoint_records = read_embedding_records(checkpoint)
    assert [record.chunk_id for record in checkpoint_records] == [
        chunks[0].chunk_id,
        chunks[1].chunk_id,
    ]
    assert [record.vector.root for record in checkpoint_records] == [
        (0.1, 0.2),
        (0.3, 0.4),
    ]
    raw = checkpoint.read_text(encoding="utf-8")
    assert secret_zero not in raw
    assert secret_one not in raw


def test_resume_after_provider_failure_completes_and_publishes(tmp_path: Path) -> None:
    chunks = (
        _chunk("First chunk text.", index=0),
        _chunk("Second chunk text.", index=1),
        _chunk("Third chunk text.", index=2),
    )
    input_path = _write_chunk_file(tmp_path / "book.chunks.jsonl", chunks)
    output_path = tmp_path / "book.embeddings.jsonl"
    checkpoint = checkpoint_path_for(output_path)
    first_provider = FakeProvider(
        responses=[
            _batch([0.1, 0.2], [0.3, 0.4]),
            EmbeddingProviderError("stop after first batch", status_code=503),
        ],
    )
    with pytest.raises(EmbeddingProviderError):
        run_embedding_pipeline(
            input_path,
            first_provider,
            output_path=output_path,
            config=_config(batch_size=2),
        )
    assert checkpoint.is_file()
    assert not output_path.exists()

    second_provider = FakeProvider(responses=[_batch([0.5, 0.6])])
    result = run_embedding_pipeline(
        input_path,
        second_provider,
        output_path=output_path,
        resume=True,
        config=_config(batch_size=2),
    )

    assert result.total_chunks == 3
    assert result.resumed_chunks == 2
    assert result.newly_embedded_chunks == 1
    assert result.request_count == 1
    assert second_provider.calls == [("Third chunk text.",)]
    assert read_embedding_records(output_path) == (
        _record_for_chunk(chunks[0], (0.1, 0.2)),
        _record_for_chunk(chunks[1], (0.3, 0.4)),
        _record_for_chunk(chunks[2], (0.5, 0.6)),
    )
    assert not checkpoint.exists()


def test_duplicate_checkpoint_records_prevent_publication(tmp_path: Path) -> None:
    chunk = _chunk("Duplicate text.", index=0)
    input_path = _write_chunk_file(tmp_path / "book.chunks.jsonl", (chunk,))
    output_path = tmp_path / "book.embeddings.jsonl"
    checkpoint = checkpoint_path_for(output_path)
    serialized = _record_for_chunk(chunk).model_dump_json()
    checkpoint.write_text(f"{serialized}\n{serialized}\n", encoding="utf-8")
    before = checkpoint.read_bytes()
    provider = FakeProvider()

    with pytest.raises(
        EmbeddingPersistenceError,
        match="duplicate chunk_id",
    ):
        run_embedding_pipeline(
            input_path,
            provider,
            output_path=output_path,
            resume=True,
            config=_config(),
        )

    assert checkpoint.read_bytes() == before
    assert not output_path.exists()
    assert provider.calls == []


def test_missing_checkpoint_records_prevent_publication(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    chunks = (
        _chunk("First chunk text.", index=0),
        _chunk("Second chunk text.", index=1),
    )
    input_path = _write_chunk_file(tmp_path / "book.chunks.jsonl", chunks)
    output_path = tmp_path / "book.embeddings.jsonl"
    checkpoint = checkpoint_path_for(output_path)
    provider = FakeProvider(responses=[_batch([0.1, 0.2], [0.3, 0.4])])

    def skip_append(self: EmbeddingCheckpoint, records: Sequence[EmbeddingRecord]) -> None:
        return None

    monkeypatch.setattr(pipeline_module.EmbeddingCheckpoint, "append_batch", skip_append)

    with pytest.raises(
        EmbeddingPersistenceError,
        match="exactly one embedding record for every input chunk",
    ):
        run_embedding_pipeline(
            input_path,
            provider,
            output_path=output_path,
            config=_config(),
        )

    assert checkpoint.is_file()
    assert read_embedding_records(checkpoint) == ()
    assert not output_path.exists()
    assert provider.calls == [("First chunk text.", "Second chunk text.")]


def test_no_chunk_text_is_persisted_in_final_output(tmp_path: Path) -> None:
    secret_text = "UNIQUE_PIPELINE_CHUNK_TEXT_SECRET_789"
    chunk = _chunk(secret_text, index=0)
    input_path = _write_chunk_file(tmp_path / "book.chunks.jsonl", (chunk,))
    provider = FakeProvider(responses=[_batch([0.1, 0.2])])

    result = run_embedding_pipeline(
        input_path,
        provider,
        output_path=tmp_path / "book.embeddings.jsonl",
        config=_config(),
    )

    raw = result.output_path.read_text(encoding="utf-8")
    assert secret_text not in raw
    assert "UNIQUE_PIPELINE_CHUNK_TEXT_SECRET" not in raw
    records = read_embedding_records(result.output_path)
    assert len(records) == 1
    assert records[0].input_sha256 == compute_input_sha256(secret_text)
    assert "text" not in records[0].model_dump()
