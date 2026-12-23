from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

import pytest
from pydantic import ValidationError

import study_agent.embeddings.manifest as manifest_module
import study_agent.embeddings.pipeline as pipeline_module
from study_agent.chunking import Chunk, ChunkContentKind, ChunkSourcePage
from study_agent.chunking.splitter import CHUNKING_VERSION, make_chunk_id
from study_agent.embeddings import (
    EMBEDDING_MANIFEST_VERSION,
    EMBEDDING_VERSION,
    EmbeddingBatch,
    EmbeddingCheckpoint,
    EmbeddingChunkSnapshot,
    EmbeddingConfig,
    EmbeddingError,
    EmbeddingIndexIncompatibleError,
    EmbeddingInputError,
    EmbeddingManifest,
    EmbeddingManifestError,
    EmbeddingManifestExistsError,
    EmbeddingManifestRecoveryRequiredError,
    EmbeddingPersistenceError,
    EmbeddingProviderError,
    EmbeddingRecord,
    EmbeddingsOutputExistsError,
    EmbeddingVector,
    build_embedding_manifest,
    check_embedding_manifest_compatibility,
    checkpoint_path_for,
    compute_input_file_sha256,
    compute_input_sha256,
    manifest_path_for,
    read_embedding_chunk_snapshot,
    read_embedding_manifest,
    read_embedding_records,
    run_embedding_pipeline,
    validate_embedding_manifest_compatibility,
    verify_embedding_chunk_snapshot,
    write_embedding_manifest,
)

_MODEL = "synthetic/embedding-model:free"
_PROVIDER = "fake-provider"
_CREATED_AT = datetime(2026, 1, 2, 3, 4, 5, tzinfo=UTC)


@dataclass
class FakeProvider:
    responses: list[object] = field(default_factory=list)
    model_id: str = _MODEL
    provider_name: str = _PROVIDER
    calls: list[tuple[str, ...]] = field(default_factory=list)
    on_embed: Callable[[], None] | None = None

    def embed(self, texts: Sequence[str]) -> EmbeddingBatch:
        self.calls.append(tuple(texts))
        if self.on_embed is not None:
            self.on_embed()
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
    chunking_version: str = CHUNKING_VERSION,
    page_start: int = 1,
    page_end: int = 1,
    content_kind: ChunkContentKind = ChunkContentKind.PROSE,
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
            chunking_version=chunking_version,
        ),
        chunk_index=index,
        chunking_version=chunking_version,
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


def _write_chunk_file(path: Path, chunks: Sequence[Chunk]) -> Path:
    path.write_text(
        "\n".join(chunk.model_dump_json() for chunk in chunks) + "\n",
        encoding="utf-8",
    )
    return path


def _batch(
    *vectors: Sequence[float],
    indexes: tuple[int, ...] | None = None,
) -> EmbeddingBatch:
    vector_models = tuple(EmbeddingVector(vector) for vector in vectors)
    resolved_indexes = indexes if indexes is not None else tuple(range(len(vector_models)))
    return EmbeddingBatch(
        returned_model=_MODEL,
        dimensions=len(vector_models[0].root),
        vectors=vector_models,
        indexes=resolved_indexes,
    )


def _record_for_chunk(
    chunk: Chunk,
    vector: tuple[float, ...] = (0.1, 0.2),
    *,
    embedding_version: str = EMBEDDING_VERSION,
    provider: str = _PROVIDER,
    requested_model: str = _MODEL,
    returned_model: str = _MODEL,
    chunking_version: str | None = None,
) -> EmbeddingRecord:
    return EmbeddingRecord(
        embedding_version=embedding_version,
        provider=provider,
        requested_model=requested_model,
        returned_model=returned_model,
        dimensions=len(vector),
        chunk_id=chunk.chunk_id,
        chunk_index=chunk.chunk_index,
        chunking_version=chunking_version or chunk.chunking_version,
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


def _manifest_for(
    input_path: Path,
    chunks: Sequence[Chunk],
    records: Sequence[EmbeddingRecord],
    *,
    config: EmbeddingConfig | None = None,
    created_at: datetime = _CREATED_AT,
    input_sha256: str | None = None,
) -> EmbeddingManifest:
    return build_embedding_manifest(
        input_path=input_path,
        input_sha256=(
            input_sha256 if input_sha256 is not None else compute_input_file_sha256(input_path)
        ),
        chunks=chunks,
        records=records,
        config=config,
        created_at=created_at,
    )


def _sample(
    tmp_path: Path,
) -> tuple[Path, tuple[Chunk, ...], tuple[EmbeddingRecord, ...], EmbeddingManifest]:
    chunks = (
        _chunk("First synthetic chunk text.", index=0),
        _chunk("Second synthetic chunk text.", index=1),
    )
    input_path = _write_chunk_file(tmp_path / "source.chunks.jsonl", chunks)
    records = (
        _record_for_chunk(chunks[0], (0.12987654321, 0.22345678901)),
        _record_for_chunk(chunks[1], (0.32345678901, 0.42345678901)),
    )
    config = EmbeddingConfig(batch_size=2, max_retries=0)
    manifest = _manifest_for(input_path, chunks, records, config=config)
    return input_path, chunks, records, manifest


def _manifest_data(manifest: EmbeddingManifest) -> dict[str, object]:
    return manifest.model_dump(mode="json")


def test_manifest_path_derivation_is_deterministic_and_creates_nothing(
    tmp_path: Path,
) -> None:
    output_path = tmp_path / "book.embeddings.jsonl"

    first = manifest_path_for(output_path)
    second = manifest_path_for(output_path)

    assert first == second == tmp_path / "book.embeddings.jsonl.manifest.json"
    assert not output_path.exists()
    assert not first.exists()
    assert list(tmp_path.iterdir()) == []


def test_manifest_errors_inherit_from_embedding_error() -> None:
    assert issubclass(EmbeddingManifestError, EmbeddingError)
    assert issubclass(EmbeddingManifestExistsError, EmbeddingError)
    assert issubclass(EmbeddingIndexIncompatibleError, EmbeddingError)


def test_build_manifest_records_identity_input_hash_and_informational_metadata(
    tmp_path: Path,
) -> None:
    input_path, chunks, records, manifest = _sample(tmp_path)
    config = EmbeddingConfig(batch_size=2, max_retries=0)
    expected_hash = hashlib.sha256(input_path.read_bytes()).hexdigest()

    assert manifest.manifest_version == EMBEDDING_MANIFEST_VERSION
    assert manifest.embedding_version == EMBEDDING_VERSION
    assert manifest.provider == _PROVIDER
    assert manifest.requested_model == _MODEL
    assert manifest.returned_model == _MODEL
    assert manifest.dimensions == 2
    assert manifest.input_filename == "source.chunks.jsonl"
    assert manifest.input_sha256 == expected_hash
    assert manifest.input_sha256 == compute_input_file_sha256(input_path)
    assert manifest.input_chunk_count == len(chunks)
    assert manifest.record_count == len(records)
    assert manifest.chunking_version == CHUNKING_VERSION
    assert manifest.created_at == _CREATED_AT
    assert manifest.embedding_config == config


def test_build_manifest_defaults_timestamp_to_aware_utc_and_default_config(
    tmp_path: Path,
) -> None:
    chunks = (_chunk("Default metadata text.", index=0),)
    (tmp_path / "nested").mkdir()
    input_path = _write_chunk_file(tmp_path / "nested" / "book.chunks.jsonl", chunks)
    records = (_record_for_chunk(chunks[0]),)

    manifest = build_embedding_manifest(
        input_path=input_path,
        input_sha256=compute_input_file_sha256(input_path),
        chunks=chunks,
        records=records,
    )

    assert manifest.created_at.tzinfo is not None
    assert manifest.created_at.utcoffset() == UTC.utcoffset(manifest.created_at)
    assert manifest.created_at.year >= 2024
    assert manifest.embedding_config == EmbeddingConfig()
    assert manifest.input_filename == "book.chunks.jsonl"


def test_manifest_model_rejects_invalid_shapes_and_extra_fields(tmp_path: Path) -> None:
    _, _, _, manifest = _sample(tmp_path)
    valid = _manifest_data(manifest)

    with pytest.raises(ValidationError, match="extra_forbidden"):
        EmbeddingManifest.model_validate({**valid, "api_key": "must-not-exist"})
    with pytest.raises(ValidationError):
        EmbeddingManifest.model_validate({**valid, "manifest_version": 2})
    with pytest.raises(ValidationError):
        EmbeddingManifest.model_validate({**valid, "input_sha256": "not-a-hash"})
    with pytest.raises(ValidationError):
        EmbeddingManifest.model_validate({**valid, "dimensions": 0})
    with pytest.raises(ValidationError, match="record_count must equal input_chunk_count"):
        EmbeddingManifest.model_validate(
            {**valid, "record_count": 3, "input_chunk_count": 2},
        )
    with pytest.raises(ValidationError, match="timezone-aware"):
        EmbeddingManifest.model_validate(
            {**valid, "created_at": "2026-01-02T03:04:05"},
        )
    with pytest.raises(ValidationError):
        manifest.record_count = 1  # type: ignore[misc]


@pytest.mark.parametrize(
    ("field_name", "value"),
    [
        pytest.param("manifest_version", True, id="version-bool"),
        pytest.param("manifest_version", 1.0, id="version-float"),
        pytest.param("manifest_version", "1", id="version-string"),
        pytest.param("created_at", 1, id="created-at-numeric-timestamp"),
        pytest.param("created_at", True, id="created-at-bool"),
        pytest.param("input_sha256", "A" * 64, id="hash-uppercase"),
        pytest.param("input_sha256", "0" * 63 + "\n", id="hash-newline"),
    ],
)
def test_manifest_model_rejects_non_strict_versions_timestamps_and_hashes(
    tmp_path: Path,
    field_name: str,
    value: object,
) -> None:
    _, _, _, manifest = _sample(tmp_path)
    data = _manifest_data(manifest)
    data[field_name] = value

    with pytest.raises(ValidationError):
        EmbeddingManifest.model_validate(data)


def test_read_manifest_requires_explicit_manifest_version(tmp_path: Path) -> None:
    _, _, _, manifest = _sample(tmp_path)
    data = _manifest_data(manifest)
    data.pop("manifest_version")
    manifest_path = tmp_path / "missing-version.manifest.json"
    manifest_path.write_text(json.dumps(data), encoding="utf-8")

    with pytest.raises(EmbeddingManifestError, match="not a valid embedding manifest"):
        read_embedding_manifest(manifest_path)


def test_build_manifest_rejects_inconsistent_or_misaligned_records(
    tmp_path: Path,
) -> None:
    chunks = (
        _chunk("First chunk.", index=0),
        _chunk("Second chunk.", index=1),
    )
    input_path = _write_chunk_file(tmp_path / "book.chunks.jsonl", chunks)
    records = (
        _record_for_chunk(chunks[0]),
        _record_for_chunk(chunks[1]),
    )
    input_sha256 = compute_input_file_sha256(input_path)

    with pytest.raises(EmbeddingManifestError, match="at least one chunk"):
        build_embedding_manifest(
            input_path=input_path,
            input_sha256=input_sha256,
            chunks=(),
            records=(),
        )
    with pytest.raises(EmbeddingManifestError, match="at least one record"):
        build_embedding_manifest(
            input_path=input_path,
            input_sha256=input_sha256,
            chunks=chunks,
            records=(),
        )
    with pytest.raises(EmbeddingManifestError, match="must equal embedding record count"):
        build_embedding_manifest(
            input_path=input_path,
            input_sha256=input_sha256,
            chunks=chunks,
            records=records[:1],
        )
    with pytest.raises(EmbeddingManifestError, match="must match input chunks in order"):
        build_embedding_manifest(
            input_path=input_path,
            input_sha256=input_sha256,
            chunks=chunks,
            records=(records[1], records[0]),
        )
    with pytest.raises(EmbeddingManifestError, match="inconsistent provider"):
        build_embedding_manifest(
            input_path=input_path,
            input_sha256=input_sha256,
            chunks=chunks,
            records=(
                records[0],
                _record_for_chunk(chunks[1], provider="other-provider"),
            ),
        )
    with pytest.raises(EmbeddingManifestError, match="inconsistent requested_model"):
        build_embedding_manifest(
            input_path=input_path,
            input_sha256=input_sha256,
            chunks=chunks,
            records=(
                records[0],
                _record_for_chunk(chunks[1], requested_model="other/model"),
            ),
        )
    with pytest.raises(EmbeddingManifestError, match="inconsistent dimensions"):
        build_embedding_manifest(
            input_path=input_path,
            input_sha256=input_sha256,
            chunks=chunks,
            records=(
                records[0],
                _record_for_chunk(chunks[1], (0.1, 0.2, 0.3)),
            ),
        )


def test_build_manifest_rejects_mismatched_chunk_provenance(tmp_path: Path) -> None:
    chunk = _chunk(
        "Provenance chunk.",
        index=0,
        page_start=1,
        page_end=1,
        heading_path=("Heading",),
    )
    input_path = _write_chunk_file(tmp_path / "book.chunks.jsonl", (chunk,))
    record = _record_for_chunk(chunk).model_copy(update={"input_sha256": "0" * 64})

    with pytest.raises(EmbeddingManifestError, match="mismatched input_sha256"):
        build_embedding_manifest(
            input_path=input_path,
            input_sha256=compute_input_file_sha256(input_path),
            chunks=(chunk,),
            records=(record,),
        )


def test_build_manifest_rejects_mixed_chunking_versions(tmp_path: Path) -> None:
    chunks = (
        _chunk("First version chunk.", index=0, chunking_version="1"),
        _chunk("Second version chunk.", index=1, chunking_version="2"),
    )
    input_path = _write_chunk_file(tmp_path / "book.chunks.jsonl", chunks)
    records = tuple(_record_for_chunk(chunk) for chunk in chunks)

    with pytest.raises(EmbeddingManifestError, match="inconsistent chunking_version"):
        build_embedding_manifest(
            input_path=input_path,
            input_sha256=compute_input_file_sha256(input_path),
            chunks=chunks,
            records=records,
        )


def test_manifest_excludes_chunk_text_vectors_and_secrets(
    tmp_path: Path,
) -> None:
    secret_text = "MANIFEST_SECRET_CHUNK_TEXT_456"
    secret_vector = (0.987654321123, 0.123456789987)
    chunk = _chunk(secret_text, index=0)
    input_path = _write_chunk_file(tmp_path / "book.chunks.jsonl", (chunk,))
    record = _record_for_chunk(chunk, secret_vector)
    manifest_path = tmp_path / "book.embeddings.jsonl.manifest.json"
    manifest = _manifest_for(input_path, (chunk,), (record,))

    write_embedding_manifest(manifest, manifest_path)

    raw = manifest_path.read_text(encoding="utf-8")
    assert secret_text not in raw
    assert "MANIFEST_SECRET_CHUNK_TEXT" not in raw
    assert "0.987654321123" not in raw
    assert "vector" not in raw
    assert "text" not in raw
    assert "api_key" not in raw
    assert "authorization" not in raw.lower()


def test_manifest_round_trips_as_utf8_json_with_persian_filename(
    tmp_path: Path,
) -> None:
    chunk = _chunk("متن آزمایشی", index=0, source_filename="کتاب.pdf")
    input_path = _write_chunk_file(tmp_path / "کتاب.chunks.jsonl", (chunk,))
    record = _record_for_chunk(chunk)
    manifest = _manifest_for(input_path, (chunk,), (record,))
    manifest_path = tmp_path / "کتاب.chunks.jsonl.manifest.json"

    written = write_embedding_manifest(manifest, manifest_path)

    assert written == manifest_path
    assert manifest_path.read_text(encoding="utf-8").endswith("\n")
    assert "کتاب.chunks.jsonl" in manifest_path.read_text(encoding="utf-8")
    assert read_embedding_manifest(manifest_path) == manifest
    assert list(tmp_path.glob("*.tmp")) == []


def test_write_manifest_rejects_existing_file_without_modification(tmp_path: Path) -> None:
    input_path, chunks, records, manifest = _sample(tmp_path)
    manifest_path = tmp_path / "book.embeddings.jsonl.manifest.json"
    manifest_path.write_text("KEEP MANIFEST\n", encoding="utf-8")

    with pytest.raises(EmbeddingManifestExistsError) as exc_info:
        write_embedding_manifest(manifest, manifest_path)

    assert exc_info.value.path == manifest_path
    assert manifest_path.read_text(encoding="utf-8") == "KEEP MANIFEST\n"
    assert manifest.input_chunk_count == len(chunks)
    assert manifest.record_count == len(records)
    assert input_path.is_file()


def test_write_manifest_is_atomic_when_link_fails_cleanly(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    input_path, chunks, records, manifest = _sample(tmp_path)
    manifest_path = tmp_path / "out" / "book.embeddings.jsonl.manifest.json"

    def fail_link(source: Path, destination: Path) -> None:
        raise OSError("link failed")

    monkeypatch.setattr(manifest_module.os, "link", fail_link)

    with pytest.raises(EmbeddingManifestError, match="cannot publish manifest"):
        write_embedding_manifest(manifest, manifest_path)

    assert not manifest_path.exists()
    assert list(manifest_path.parent.iterdir()) == []
    assert input_path.is_file()
    assert len(chunks) == len(records) == 2


def test_write_manifest_is_atomic_when_write_sync_fails(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _, _, _, manifest = _sample(tmp_path)
    manifest_path = tmp_path / "book.embeddings.jsonl.manifest.json"

    def fail_fsync(descriptor: int) -> None:
        raise OSError("fsync failed")

    monkeypatch.setattr(manifest_module.os, "fsync", fail_fsync)

    with pytest.raises(EmbeddingManifestError, match="cannot write manifest"):
        write_embedding_manifest(manifest, manifest_path)

    assert not manifest_path.exists()
    assert [path for path in tmp_path.iterdir() if path.name.endswith(".tmp")] == []


def test_embedding_chunk_snapshot_keeps_original_bytes_and_hash_after_file_change(
    tmp_path: Path,
) -> None:
    chunks = (
        _chunk("Snapshot first chunk.", index=0),
        _chunk("Snapshot second chunk.", index=1),
    )
    input_path = _write_chunk_file(tmp_path / "book.chunks.jsonl", chunks)
    original_bytes = input_path.read_bytes()
    snapshot = read_embedding_chunk_snapshot(input_path)

    assert isinstance(snapshot, EmbeddingChunkSnapshot)
    assert snapshot.path == input_path
    assert snapshot.chunks == chunks
    assert snapshot.input_sha256 == hashlib.sha256(original_bytes).hexdigest()
    verify_embedding_chunk_snapshot(snapshot)

    input_path.write_bytes(original_bytes + b"\n")

    with pytest.raises(EmbeddingInputError, match="changed during embedding") as exc_info:
        verify_embedding_chunk_snapshot(snapshot)
    assert exc_info.value.path == input_path
    assert snapshot.input_sha256 == hashlib.sha256(original_bytes).hexdigest()
    assert snapshot.chunks == chunks
    assert compute_input_file_sha256(input_path) != snapshot.input_sha256


def test_manifest_builder_uses_snapshotted_hash_not_later_file_contents(
    tmp_path: Path,
) -> None:
    chunk = _chunk("Snapshot builder chunk.", index=0)
    input_path = _write_chunk_file(tmp_path / "book.chunks.jsonl", (chunk,))
    snapshot = read_embedding_chunk_snapshot(input_path)
    record = _record_for_chunk(chunk)

    input_path.write_text("mutated input after snapshot\n", encoding="utf-8")
    manifest = build_embedding_manifest(
        input_path=input_path,
        input_sha256=snapshot.input_sha256,
        chunks=snapshot.chunks,
        records=(record,),
    )

    assert manifest.input_sha256 == snapshot.input_sha256
    assert manifest.input_sha256 != compute_input_file_sha256(input_path)
    assert manifest.input_filename == "book.chunks.jsonl"


def test_read_manifest_rejects_missing_directory_fifo_and_symlinks(
    tmp_path: Path,
) -> None:
    _, _, _, manifest = _sample(tmp_path)
    valid_path = tmp_path / "valid.manifest.json"
    write_embedding_manifest(manifest, valid_path)
    before = valid_path.read_bytes()

    with pytest.raises(EmbeddingManifestError, match="does not exist"):
        read_embedding_manifest(tmp_path / "missing.manifest.json")
    with pytest.raises(EmbeddingManifestError, match="directory"):
        read_embedding_manifest(tmp_path)
    fifo = tmp_path / "manifest.fifo"
    os.mkfifo(fifo)
    with pytest.raises(EmbeddingManifestError, match="not a regular file"):
        read_embedding_manifest(fifo)

    link = tmp_path / "link.manifest.json"
    link.symlink_to(valid_path)
    with pytest.raises(EmbeddingManifestError, match="symbolic link"):
        read_embedding_manifest(link)
    assert valid_path.read_bytes() == before

    dangling = tmp_path / "dangling.manifest.json"
    dangling.symlink_to(tmp_path / "missing-target.manifest.json")
    with pytest.raises(EmbeddingManifestError, match="symbolic link"):
        read_embedding_manifest(dangling)
    assert not (tmp_path / "missing-target.manifest.json").exists()


@pytest.mark.parametrize(
    ("payload", "match"),
    [
        pytest.param(b"\xff\xfe", "not valid UTF-8", id="invalid-utf8"),
        pytest.param(b"", "not valid JSON", id="empty"),
        pytest.param(b'{"manifest_version": 1,', "not valid JSON", id="truncated"),
        pytest.param(
            json.dumps({"manifest_version": 1, "unknown": "value"}).encode("utf-8"),
            "not a valid embedding manifest",
            id="unknown-field",
        ),
    ],
)
def test_read_manifest_rejects_corrupt_or_invalid_content_without_modifying_it(
    tmp_path: Path,
    payload: bytes,
    match: str,
) -> None:
    manifest_path = tmp_path / "corrupt.manifest.json"
    manifest_path.write_bytes(payload)
    before = manifest_path.read_bytes()

    with pytest.raises(EmbeddingManifestError, match=match) as exc_info:
        read_embedding_manifest(manifest_path)

    assert exc_info.value.path == manifest_path
    assert "value" not in str(exc_info.value)
    assert manifest_path.read_bytes() == before


def test_write_manifest_rejects_symlink_destination_without_changing_target(
    tmp_path: Path,
) -> None:
    _, _, _, manifest = _sample(tmp_path)
    target = tmp_path / "target.manifest.json"
    target.write_text("KEEP TARGET\n", encoding="utf-8")
    link = tmp_path / "link.manifest.json"
    link.symlink_to(target)

    with pytest.raises(EmbeddingManifestExistsError):
        write_embedding_manifest(manifest, link)

    assert target.read_text(encoding="utf-8") == "KEEP TARGET\n"
    assert link.is_symlink()


def test_compatibility_check_accepts_matching_manifest(tmp_path: Path) -> None:
    input_path, chunks, records, manifest = _sample(tmp_path)

    check = check_embedding_manifest_compatibility(
        manifest,
        input_path=input_path,
        chunks=chunks,
        records=records,
        provider=_PROVIDER,
        requested_model=_MODEL,
    )

    assert check.compatible
    assert check.mismatches == ()
    validate_embedding_manifest_compatibility(
        manifest,
        input_path=input_path,
        chunks=chunks,
        records=records,
        provider=_PROVIDER,
        requested_model=_MODEL,
        returned_model=_MODEL,
        dimensions=2,
    )


@pytest.mark.parametrize(
    ("update", "expected_mismatch"),
    [
        pytest.param(
            {"embedding_version": "0"},
            "embedding_version mismatch",
            id="embedding-version",
        ),
        pytest.param({"provider": "other-provider"}, "provider mismatch", id="provider"),
        pytest.param(
            {"requested_model": "other/model"},
            "requested_model mismatch",
            id="requested-model",
        ),
        pytest.param({"input_sha256": "0" * 64}, "input_sha256 mismatch", id="input-sha"),
        pytest.param(
            {"chunking_version": "2"},
            "chunking_version mismatch",
            id="chunking-version",
        ),
    ],
)
def test_compatibility_check_reports_each_identity_mismatch(
    tmp_path: Path,
    update: dict[str, object],
    expected_mismatch: str,
) -> None:
    input_path, chunks, records, manifest = _sample(tmp_path)
    mismatched = manifest.model_copy(update=update)

    check = check_embedding_manifest_compatibility(
        mismatched,
        input_path=input_path,
        chunks=chunks,
        records=records,
        provider=_PROVIDER,
        requested_model=_MODEL,
    )

    assert not check.compatible
    assert expected_mismatch in check.mismatches
    with pytest.raises(EmbeddingIndexIncompatibleError, match=expected_mismatch) as exc_info:
        validate_embedding_manifest_compatibility(
            mismatched,
            input_path=input_path,
            chunks=chunks,
            records=records,
            provider=_PROVIDER,
            requested_model=_MODEL,
        )
    assert expected_mismatch in exc_info.value.mismatches


def test_compatibility_check_detects_changed_input_content(tmp_path: Path) -> None:
    input_path, chunks, records, manifest = _sample(tmp_path)
    input_path.write_bytes(input_path.read_bytes() + b"\n")

    check = check_embedding_manifest_compatibility(
        manifest,
        input_path=input_path,
        chunks=chunks,
        records=records,
        provider=_PROVIDER,
        requested_model=_MODEL,
    )

    assert not check.compatible
    assert "input_sha256 mismatch" in check.mismatches


def test_compatibility_check_detects_dimensions_and_record_integrity_mismatches(
    tmp_path: Path,
) -> None:
    input_path, chunks, records, manifest = _sample(tmp_path)

    check = check_embedding_manifest_compatibility(
        manifest,
        input_path=input_path,
        chunks=chunks,
        records=(
            _record_for_chunk(chunks[0], (0.1, 0.2, 0.3)),
            _record_for_chunk(chunks[1], (0.4, 0.5, 0.6)),
        ),
        provider=_PROVIDER,
        requested_model=_MODEL,
        dimensions=3,
    )

    assert not check.compatible
    assert "dimensions mismatch" in check.mismatches
    assert "index record dimensions mismatch" in check.mismatches

    order_check = check_embedding_manifest_compatibility(
        manifest,
        input_path=input_path,
        chunks=chunks,
        records=(records[1], records[0]),
        provider=_PROVIDER,
        requested_model=_MODEL,
    )
    assert "record chunk order mismatch" in order_check.mismatches

    record_identity_check = check_embedding_manifest_compatibility(
        manifest,
        input_path=input_path,
        chunks=chunks,
        records=(
            _record_for_chunk(chunks[0], provider="other-provider"),
            _record_for_chunk(chunks[1], requested_model="other/model"),
        ),
        provider=_PROVIDER,
        requested_model=_MODEL,
    )
    assert "index record provider mismatch" in record_identity_check.mismatches
    assert "index record requested_model mismatch" in record_identity_check.mismatches


def test_compatibility_check_detects_chunking_version_and_count_mismatch(
    tmp_path: Path,
) -> None:
    input_path, chunks, records, manifest = _sample(tmp_path)
    other_chunk = _chunk("Other version chunk.", index=2, chunking_version="2")

    check = check_embedding_manifest_compatibility(
        manifest,
        input_path=input_path,
        chunks=(chunks[0], other_chunk),
        records=records,
        provider=_PROVIDER,
        requested_model=_MODEL,
    )

    assert "chunking_version mismatch" in check.mismatches
    assert "record chunk order mismatch" in check.mismatches

    count_check = check_embedding_manifest_compatibility(
        manifest,
        input_path=input_path,
        chunks=chunks,
        records=records[:1],
        provider=_PROVIDER,
        requested_model=_MODEL,
    )
    assert "record_count mismatch" in count_check.mismatches


@pytest.mark.parametrize(
    ("field_name", "update"),
    [
        pytest.param("chunk_index", {"chunk_index": 99}, id="chunk-index"),
        pytest.param("chunking_version", {"chunking_version": "2"}, id="chunking-version"),
        pytest.param("source_filename", {"source_filename": "other.pdf"}, id="source-filename"),
        pytest.param("page_start", {"page_start": 2}, id="page-start"),
        pytest.param("page_end", {"page_end": 3}, id="page-end"),
        pytest.param("content_kind", {"content_kind": ChunkContentKind.CODE}, id="content-kind"),
        pytest.param("heading_path", {"heading_path": ("Other heading",)}, id="heading-path"),
        pytest.param("overlap_chars", {"overlap_chars": 2}, id="overlap-chars"),
        pytest.param("chunk_char_count", {"chunk_char_count": 500}, id="chunk-char-count"),
        pytest.param("input_chars", {"input_chars": 500}, id="input-chars"),
        pytest.param("input_sha256", {"input_sha256": "0" * 64}, id="input-sha"),
    ],
)
def test_compatibility_check_detects_every_record_to_chunk_provenance_mismatch(
    tmp_path: Path,
    field_name: str,
    update: dict[str, object],
) -> None:
    chunk = _chunk(
        "Provenance compatibility chunk.",
        index=0,
        page_start=1,
        page_end=2,
        content_kind=ChunkContentKind.PROSE,
        heading_path=("Original heading",),
        overlap_chars=1,
    )
    input_path = _write_chunk_file(tmp_path / "book.chunks.jsonl", (chunk,))
    record = _record_for_chunk(chunk)
    manifest = _manifest_for(input_path, (chunk,), (record,))
    mutated = record.model_copy(update=update)

    check = check_embedding_manifest_compatibility(
        manifest,
        input_path=input_path,
        chunks=(chunk,),
        records=(mutated,),
        provider=_PROVIDER,
        requested_model=_MODEL,
    )

    assert not check.compatible
    assert f"index record {field_name} mismatch" in check.mismatches
    with pytest.raises(
        EmbeddingIndexIncompatibleError,
        match=f"index record {field_name} mismatch",
    ):
        validate_embedding_manifest_compatibility(
            manifest,
            input_path=input_path,
            chunks=(chunk,),
            records=(mutated,),
            provider=_PROVIDER,
            requested_model=_MODEL,
        )


def test_compatibility_check_handles_unknown_record_chunk_id(tmp_path: Path) -> None:
    input_path, chunks, records, manifest = _sample(tmp_path)
    orphan_chunk = _chunk("Orphan chunk.", index=99)
    orphan_record = _record_for_chunk(orphan_chunk)

    check = check_embedding_manifest_compatibility(
        manifest,
        input_path=input_path,
        chunks=chunks,
        records=(orphan_record, *records[1:]),
        provider=_PROVIDER,
        requested_model=_MODEL,
    )

    assert not check.compatible
    assert "index record chunk_id mismatch" in check.mismatches
    assert "record chunk order mismatch" in check.mismatches


def test_compatibility_checks_returned_model_only_when_explicitly_supplied(
    tmp_path: Path,
) -> None:
    requested_model = "synthetic/requested-model:free"
    returned_model = "synthetic/returned-model:free"
    chunk = _chunk("Model alias compatibility chunk.", index=0)
    input_path = _write_chunk_file(tmp_path / "book.chunks.jsonl", (chunk,))
    record = _record_for_chunk(
        chunk,
        requested_model=requested_model,
        returned_model=returned_model,
    )
    manifest = _manifest_for(input_path, (chunk,), (record,))

    assert manifest.requested_model == requested_model
    assert manifest.returned_model == returned_model

    implicit_check = check_embedding_manifest_compatibility(
        manifest,
        input_path=input_path,
        chunks=(chunk,),
        records=(record,),
        provider=_PROVIDER,
        requested_model=requested_model,
    )
    assert implicit_check.compatible

    explicit_check = check_embedding_manifest_compatibility(
        manifest,
        input_path=input_path,
        chunks=(chunk,),
        records=(record,),
        provider=_PROVIDER,
        requested_model=requested_model,
        returned_model=returned_model,
    )
    assert explicit_check.compatible

    returned_mismatch = check_embedding_manifest_compatibility(
        manifest,
        input_path=input_path,
        chunks=(chunk,),
        records=(record,),
        provider=_PROVIDER,
        requested_model=requested_model,
        returned_model="synthetic/other-returned-model:free",
    )
    assert not returned_mismatch.compatible
    assert "returned_model mismatch" in returned_mismatch.mismatches

    record_manifest_mismatch = check_embedding_manifest_compatibility(
        manifest,
        input_path=input_path,
        chunks=(chunk,),
        records=(
            _record_for_chunk(
                chunk,
                requested_model=requested_model,
                returned_model="synthetic/other-returned-model:free",
            ),
        ),
        provider=_PROVIDER,
        requested_model=requested_model,
    )
    assert not record_manifest_mismatch.compatible
    assert "index record returned_model mismatch" in record_manifest_mismatch.mismatches


def test_informational_metadata_changes_do_not_break_compatibility(
    tmp_path: Path,
) -> None:
    input_path, chunks, records, manifest = _sample(tmp_path)
    renamed_path = tmp_path / "renamed.chunks.jsonl"
    renamed_path.write_bytes(input_path.read_bytes())
    alternate_manifest = _manifest_for(
        renamed_path,
        chunks,
        records,
        config=EmbeddingConfig(batch_size=8, max_retries=4),
        created_at=datetime(2030, 5, 6, tzinfo=UTC),
    )

    assert alternate_manifest.input_filename == "renamed.chunks.jsonl"
    assert alternate_manifest.input_sha256 == manifest.input_sha256
    assert alternate_manifest.embedding_config != manifest.embedding_config
    assert alternate_manifest.created_at != manifest.created_at
    assert check_embedding_manifest_compatibility(
        alternate_manifest,
        input_path=input_path,
        chunks=chunks,
        records=records,
        provider=_PROVIDER,
        requested_model=_MODEL,
    ).compatible


def test_pipeline_writes_manifest_alongside_final_output_without_leaking_content(
    tmp_path: Path,
) -> None:
    secret_text = "PIPELINE_MANIFEST_SECRET_CHUNK_TEXT_123"
    chunks = (
        _chunk(secret_text, index=0),
        _chunk("Second pipeline chunk.", index=1),
    )
    input_path = _write_chunk_file(tmp_path / "book.chunks.jsonl", chunks)
    output_path = tmp_path / "indexes" / "book.embeddings.jsonl"
    provider = FakeProvider(
        responses=[_batch([0.76543219876, 0.15432198765], [0.3, 0.4], indexes=(1, 0))],
    )
    config = EmbeddingConfig(batch_size=2, max_retries=0)

    result = run_embedding_pipeline(
        input_path,
        provider,
        output_path=output_path,
        config=config,
    )

    expected_manifest_path = manifest_path_for(output_path)
    assert result.manifest_path == expected_manifest_path
    assert result.output_path == output_path
    assert expected_manifest_path.is_file()
    assert not checkpoint_path_for(output_path).exists()
    manifest = read_embedding_manifest(expected_manifest_path)
    records = read_embedding_records(output_path)
    assert manifest.input_filename == "book.chunks.jsonl"
    assert manifest.input_sha256 == compute_input_file_sha256(input_path)
    assert manifest.input_chunk_count == len(chunks)
    assert manifest.record_count == len(records)
    assert manifest.provider == _PROVIDER
    assert manifest.requested_model == _MODEL
    assert manifest.returned_model == _MODEL
    assert manifest.dimensions == 2
    assert manifest.embedding_config == config
    assert check_embedding_manifest_compatibility(
        manifest,
        input_path=input_path,
        chunks=chunks,
        records=records,
        provider=_PROVIDER,
        requested_model=_MODEL,
    ).compatible
    raw = expected_manifest_path.read_text(encoding="utf-8")
    assert secret_text not in raw
    assert "PIPELINE_MANIFEST_SECRET_CHUNK_TEXT" not in raw
    assert "0.76543219876" not in raw
    assert "vector" not in raw


def test_pipeline_rejects_existing_manifest_without_overwriting_or_provider_calls(
    tmp_path: Path,
) -> None:
    chunk = _chunk("Existing manifest text.", index=0)
    input_path = _write_chunk_file(tmp_path / "book.chunks.jsonl", (chunk,))
    output_path = tmp_path / "book.embeddings.jsonl"
    manifest_path = manifest_path_for(output_path)
    manifest_path.write_text("KEEP EXISTING MANIFEST\n", encoding="utf-8")
    provider = FakeProvider()

    with pytest.raises(EmbeddingManifestExistsError) as exc_info:
        run_embedding_pipeline(
            input_path,
            provider,
            output_path=output_path,
            config=EmbeddingConfig(max_retries=0),
        )

    assert exc_info.value.path == manifest_path
    assert manifest_path.read_text(encoding="utf-8") == "KEEP EXISTING MANIFEST\n"
    assert not output_path.exists()
    assert not checkpoint_path_for(output_path).exists()
    assert provider.calls == []


def test_pipeline_does_not_publish_manifest_on_provider_failure(tmp_path: Path) -> None:
    chunk = _chunk("Provider failure manifest text.", index=0)
    input_path = _write_chunk_file(tmp_path / "book.chunks.jsonl", (chunk,))
    output_path = tmp_path / "book.embeddings.jsonl"
    checkpoint = checkpoint_path_for(output_path)
    manifest_path = manifest_path_for(output_path)
    provider = FakeProvider(
        responses=[EmbeddingProviderError("synthetic failure", status_code=503)],
    )

    with pytest.raises(EmbeddingProviderError):
        run_embedding_pipeline(
            input_path,
            provider,
            output_path=output_path,
            config=EmbeddingConfig(max_retries=0),
        )

    assert checkpoint.is_file()
    assert not output_path.exists()
    assert not manifest_path.exists()


def test_pipeline_resume_publishes_manifest_after_completed_checkpoint(
    tmp_path: Path,
) -> None:
    chunks = (
        _chunk("First resumed chunk.", index=0),
        _chunk("Second resumed chunk.", index=1),
    )
    input_path = _write_chunk_file(tmp_path / "book.chunks.jsonl", chunks)
    output_path = tmp_path / "book.embeddings.jsonl"
    checkpoint = checkpoint_path_for(output_path)
    with EmbeddingCheckpoint.create(checkpoint) as writer:
        writer.append_batch([_record_for_chunk(chunks[0], (0.1, 0.2))])
    provider = FakeProvider(responses=[_batch([0.3, 0.4])])

    result = run_embedding_pipeline(
        input_path,
        provider,
        output_path=output_path,
        resume=True,
        config=EmbeddingConfig(max_retries=0),
    )

    manifest = read_embedding_manifest(result.manifest_path)
    assert manifest.record_count == 2
    assert manifest.input_sha256 == compute_input_file_sha256(input_path)
    assert not checkpoint.exists()
    assert result.manifest_path == manifest_path_for(output_path)
    assert provider.calls == [("Second resumed chunk.",)]


def test_pipeline_rejects_input_mutated_after_snapshot_without_regeneration(
    tmp_path: Path,
) -> None:
    chunks = (
        _chunk("Snapshot pipeline first chunk.", index=0),
        _chunk("Snapshot pipeline second chunk.", index=1),
    )
    input_path = _write_chunk_file(tmp_path / "book.chunks.jsonl", chunks)
    original_bytes = input_path.read_bytes()
    output_path = tmp_path / "book.embeddings.jsonl"
    checkpoint = checkpoint_path_for(output_path)
    provider = FakeProvider(
        responses=[_batch([0.1, 0.2], [0.3, 0.4])],
        on_embed=lambda: input_path.write_bytes(original_bytes + b"\n"),
    )

    with pytest.raises(EmbeddingInputError, match="changed during embedding") as exc_info:
        run_embedding_pipeline(
            input_path,
            provider,
            output_path=output_path,
            config=EmbeddingConfig(max_retries=0),
        )

    assert exc_info.value.path == input_path
    assert provider.calls == [("Snapshot pipeline first chunk.", "Snapshot pipeline second chunk.")]
    assert checkpoint.is_file()
    assert read_embedding_records(checkpoint) == (
        _record_for_chunk(chunks[0], (0.1, 0.2)),
        _record_for_chunk(chunks[1], (0.3, 0.4)),
    )
    assert not output_path.exists()
    assert not manifest_path_for(output_path).exists()

    input_path.write_bytes(original_bytes)
    recovery_provider = FakeProvider()
    result = run_embedding_pipeline(
        input_path,
        recovery_provider,
        output_path=output_path,
        resume=True,
        config=EmbeddingConfig(max_retries=0),
    )

    assert result.request_count == 0
    assert recovery_provider.calls == []
    assert output_path.is_file()
    assert manifest_path_for(output_path).is_file()
    assert not checkpoint.exists()


def test_pipeline_rejects_input_mutated_during_manifest_construction(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    chunks = (
        _chunk("Manifest race first chunk.", index=0),
        _chunk("Manifest race second chunk.", index=1),
    )
    input_path = _write_chunk_file(tmp_path / "book.chunks.jsonl", chunks)
    original_bytes = input_path.read_bytes()
    output_path = tmp_path / "book.embeddings.jsonl"
    manifest_path = manifest_path_for(output_path)
    checkpoint = checkpoint_path_for(output_path)
    provider = FakeProvider(responses=[_batch([0.1, 0.2], [0.3, 0.4])])
    original_build = pipeline_module.build_embedding_manifest
    build_calls = 0

    def mutate_during_build(*args: object, **kwargs: object) -> EmbeddingManifest:
        nonlocal build_calls
        build_calls += 1
        manifest = original_build(*args, **kwargs)
        input_path.write_bytes(original_bytes + b"\n")
        return manifest

    with monkeypatch.context() as patch:
        patch.setattr(
            pipeline_module,
            "build_embedding_manifest",
            mutate_during_build,
        )
        with pytest.raises(
            EmbeddingInputError,
            match="changed during embedding",
        ) as exc_info:
            run_embedding_pipeline(
                input_path,
                provider,
                output_path=output_path,
                config=EmbeddingConfig(max_retries=0),
            )

    assert exc_info.value.path == input_path
    assert build_calls == 1
    assert provider.calls == [("Manifest race first chunk.", "Manifest race second chunk.")]
    assert checkpoint.is_file()
    assert read_embedding_records(checkpoint) == (
        _record_for_chunk(chunks[0], (0.1, 0.2)),
        _record_for_chunk(chunks[1], (0.3, 0.4)),
    )
    assert not output_path.exists()
    assert not manifest_path.exists()


def test_recovery_rejects_input_mutated_during_manifest_construction(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    chunk = _chunk("Recovery manifest race chunk.", index=0)
    input_path = _write_chunk_file(tmp_path / "book.chunks.jsonl", (chunk,))
    original_bytes = input_path.read_bytes()
    output_path = tmp_path / "book.embeddings.jsonl"
    manifest_path = manifest_path_for(output_path)
    with EmbeddingCheckpoint.create(output_path) as writer:
        writer.append_batch((_record_for_chunk(chunk, (0.1, 0.2)),))
    published_bytes = output_path.read_bytes()
    provider = FakeProvider()
    original_build = pipeline_module.build_embedding_manifest
    build_calls = 0

    def mutate_during_build(*args: object, **kwargs: object) -> EmbeddingManifest:
        nonlocal build_calls
        build_calls += 1
        manifest = original_build(*args, **kwargs)
        input_path.write_bytes(original_bytes + b"\n")
        return manifest

    with monkeypatch.context() as patch:
        patch.setattr(
            pipeline_module,
            "build_embedding_manifest",
            mutate_during_build,
        )
        with pytest.raises(
            EmbeddingInputError,
            match="changed during embedding",
        ) as exc_info:
            run_embedding_pipeline(
                input_path,
                provider,
                output_path=output_path,
                resume=True,
                config=EmbeddingConfig(max_retries=0),
            )

    assert exc_info.value.path == input_path
    assert build_calls == 1
    assert provider.calls == []
    assert not manifest_path.exists()
    assert output_path.read_bytes() == published_bytes


def test_manifest_publication_failure_recovers_without_provider_calls(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    secret_text = "RECOVERY_SECRET_CHUNK_TEXT_321"
    chunks = (
        _chunk(secret_text, index=0),
        _chunk("Second recovery chunk.", index=1),
    )
    input_path = _write_chunk_file(tmp_path / "book.chunks.jsonl", chunks)
    output_path = tmp_path / "indexes" / "book.embeddings.jsonl"
    manifest_path = manifest_path_for(output_path)
    provider = FakeProvider(
        responses=[_batch([0.111111111, 0.222222222], [0.333333333, 0.444444444])],
    )

    def fail_manifest(*_: object) -> None:
        raise EmbeddingManifestError(manifest_path, "synthetic manifest failure")

    with monkeypatch.context() as patch:
        patch.setattr(pipeline_module, "write_embedding_manifest", fail_manifest)
        with pytest.raises(
            EmbeddingManifestRecoveryRequiredError,
            match="--resume",
        ) as exc_info:
            run_embedding_pipeline(
                input_path,
                provider,
                output_path=output_path,
                config=EmbeddingConfig(max_retries=0),
            )

    error = exc_info.value
    assert isinstance(error, EmbeddingManifestError)
    assert error.path == manifest_path
    assert error.output_path == output_path
    assert error.manifest_path == manifest_path
    assert error.failure_detail == "synthetic manifest failure"
    assert "synthetic manifest failure" in str(error)
    assert "index was published" in str(error)
    assert output_path.is_file()
    assert not manifest_path.exists()
    assert not checkpoint_path_for(output_path).exists()
    assert provider.calls == [(secret_text, "Second recovery chunk.")]
    published_bytes = output_path.read_bytes()
    published_records = read_embedding_records(output_path)
    assert published_records == (
        _record_for_chunk(chunks[0], (0.111111111, 0.222222222)),
        _record_for_chunk(chunks[1], (0.333333333, 0.444444444)),
    )

    recovery_provider = FakeProvider()
    result = run_embedding_pipeline(
        input_path,
        recovery_provider,
        output_path=output_path,
        resume=True,
        config=EmbeddingConfig(max_retries=0),
    )

    assert recovery_provider.calls == []
    assert result.input_path == input_path
    assert result.output_path == output_path
    assert result.manifest_path == manifest_path
    assert result.total_chunks == 2
    assert result.newly_embedded_chunks == 0
    assert result.resumed_chunks == 2
    assert result.request_count == 0
    assert result.provider == _PROVIDER
    assert result.requested_model == _MODEL
    assert result.returned_model == _MODEL
    assert result.dimensions == 2
    assert output_path.read_bytes() == published_bytes
    assert manifest_path.is_file()
    manifest = read_embedding_manifest(manifest_path)
    assert manifest.input_sha256 == compute_input_file_sha256(input_path)
    assert manifest.input_chunk_count == 2
    assert manifest.record_count == 2
    assert check_embedding_manifest_compatibility(
        manifest,
        input_path=input_path,
        chunks=chunks,
        records=published_records,
        provider=_PROVIDER,
        requested_model=_MODEL,
    ).compatible
    raw = manifest_path.read_text(encoding="utf-8")
    assert secret_text not in raw
    assert "RECOVERY_SECRET_CHUNK_TEXT" not in raw
    assert "0.111111111" not in raw
    assert "vector" not in raw


def test_recovery_preserves_distinct_requested_and_returned_models(
    tmp_path: Path,
) -> None:
    requested_model = "synthetic/requested-alias:free"
    returned_model = "synthetic/returned-canonical:free"
    chunks = (
        _chunk("First model alias recovery chunk.", index=0),
        _chunk("Second model alias recovery chunk.", index=1),
    )
    input_path = _write_chunk_file(tmp_path / "book.chunks.jsonl", chunks)
    output_path = tmp_path / "book.embeddings.jsonl"
    manifest_path = manifest_path_for(output_path)
    published_records = (
        _record_for_chunk(
            chunks[0],
            (0.11, 0.22),
            requested_model=requested_model,
            returned_model=returned_model,
        ),
        _record_for_chunk(
            chunks[1],
            (0.33, 0.44),
            requested_model=requested_model,
            returned_model=returned_model,
        ),
    )
    with EmbeddingCheckpoint.create(output_path) as writer:
        writer.append_batch(published_records)
    published_bytes = output_path.read_bytes()
    provider = FakeProvider(model_id=requested_model, provider_name=_PROVIDER)

    result = run_embedding_pipeline(
        input_path,
        provider,
        output_path=output_path,
        resume=True,
        config=EmbeddingConfig(max_retries=0),
    )

    assert provider.calls == []
    assert result.request_count == 0
    assert result.newly_embedded_chunks == 0
    assert result.resumed_chunks == 2
    assert result.provider == _PROVIDER
    assert result.requested_model == requested_model
    assert result.returned_model == returned_model
    assert result.dimensions == 2
    assert output_path.read_bytes() == published_bytes
    manifest = read_embedding_manifest(manifest_path)
    assert manifest.provider == _PROVIDER
    assert manifest.requested_model == requested_model
    assert manifest.returned_model == returned_model
    assert manifest.input_sha256 == compute_input_file_sha256(input_path)
    assert manifest.record_count == 2
    assert check_embedding_manifest_compatibility(
        manifest,
        input_path=input_path,
        chunks=chunks,
        records=published_records,
        provider=_PROVIDER,
        requested_model=requested_model,
        returned_model=returned_model,
    ).compatible


def test_recovery_rejects_inconsistent_returned_models_without_modification(
    tmp_path: Path,
) -> None:
    chunks = (
        _chunk("First inconsistent model chunk.", index=0),
        _chunk("Second inconsistent model chunk.", index=1),
    )
    input_path = _write_chunk_file(tmp_path / "book.chunks.jsonl", chunks)
    output_path = tmp_path / "book.embeddings.jsonl"
    manifest_path = manifest_path_for(output_path)
    with EmbeddingCheckpoint.create(output_path) as writer:
        writer.append_batch(
            (
                _record_for_chunk(
                    chunks[0],
                    (0.11, 0.22),
                    requested_model=_MODEL,
                    returned_model="synthetic/returned-first:free",
                ),
                _record_for_chunk(
                    chunks[1],
                    (0.33, 0.44),
                    requested_model=_MODEL,
                    returned_model="synthetic/returned-second:free",
                ),
            )
        )
    published_bytes = output_path.read_bytes()
    provider = FakeProvider()

    with pytest.raises(EmbeddingPersistenceError, match="mismatched returned_model"):
        run_embedding_pipeline(
            input_path,
            provider,
            output_path=output_path,
            resume=True,
            config=EmbeddingConfig(max_retries=0),
        )

    assert provider.calls == []
    assert output_path.read_bytes() == published_bytes
    assert not manifest_path.exists()


def test_published_index_without_manifest_requires_resume_for_recovery(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    chunk = _chunk("Recovery requires resume chunk.", index=0)
    input_path = _write_chunk_file(tmp_path / "book.chunks.jsonl", (chunk,))
    output_path = tmp_path / "book.embeddings.jsonl"
    manifest_path = manifest_path_for(output_path)
    provider = FakeProvider(responses=[_batch([0.1, 0.2])])

    def fail_manifest(*_: object) -> None:
        raise EmbeddingManifestError(manifest_path, "synthetic manifest failure")

    with monkeypatch.context() as patch:
        patch.setattr(pipeline_module, "write_embedding_manifest", fail_manifest)
        with pytest.raises(EmbeddingManifestRecoveryRequiredError):
            run_embedding_pipeline(
                input_path,
                provider,
                output_path=output_path,
                config=EmbeddingConfig(max_retries=0),
            )
    published_bytes = output_path.read_bytes()
    second_provider = FakeProvider()

    with pytest.raises(EmbeddingsOutputExistsError):
        run_embedding_pipeline(
            input_path,
            second_provider,
            output_path=output_path,
            resume=False,
            config=EmbeddingConfig(max_retries=0),
        )

    assert second_provider.calls == []
    assert output_path.read_bytes() == published_bytes
    assert not manifest_path.exists()


def test_recovery_rejects_incompatible_published_index_without_modification(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    chunk = _chunk("Original recovery chunk.", index=0)
    input_path = _write_chunk_file(tmp_path / "book.chunks.jsonl", (chunk,))
    output_path = tmp_path / "book.embeddings.jsonl"
    manifest_path = manifest_path_for(output_path)
    provider = FakeProvider(responses=[_batch([0.1, 0.2])])

    def fail_manifest(*_: object) -> None:
        raise EmbeddingManifestError(manifest_path, "synthetic manifest failure")

    with monkeypatch.context() as patch:
        patch.setattr(pipeline_module, "write_embedding_manifest", fail_manifest)
        with pytest.raises(EmbeddingManifestRecoveryRequiredError):
            run_embedding_pipeline(
                input_path,
                provider,
                output_path=output_path,
                config=EmbeddingConfig(max_retries=0),
            )
    published_bytes = output_path.read_bytes()
    _write_chunk_file(
        input_path,
        (_chunk("Different recovery chunk.", index=0),),
    )
    recovery_provider = FakeProvider()

    with pytest.raises(EmbeddingPersistenceError, match="not present in the input"):
        run_embedding_pipeline(
            input_path,
            recovery_provider,
            output_path=output_path,
            resume=True,
            config=EmbeddingConfig(max_retries=0),
        )

    assert recovery_provider.calls == []
    assert output_path.read_bytes() == published_bytes
    assert not manifest_path.exists()
