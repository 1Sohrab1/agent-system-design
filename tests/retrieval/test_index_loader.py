from __future__ import annotations

import json
import os
import stat
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import pytest
from pydantic import ValidationError

from study_agent.chunking import Chunk, ChunkContentKind, ChunkSourcePage
from study_agent.chunking.splitter import CHUNKING_VERSION, make_chunk_id
from study_agent.embeddings import (
    EmbeddingIndexIncompatibleError,
    EmbeddingIndexNotFoundError,
    EmbeddingIndexValidationError,
    EmbeddingRecord,
    EmbeddingVector,
    build_embedding_manifest,
    compute_input_file_sha256,
    compute_input_sha256,
    inspect_embedding_index,
    load_embedding_index,
    manifest_path_for,
    write_embedding_manifest,
)

_MODEL = "synthetic/embedding-model:free"
_PROVIDER = "fake-provider"


@dataclass(frozen=True)
class IndexFixture:
    chunks_path: Path
    index_path: Path
    manifest_path: Path
    chunks: tuple[Chunk, ...]
    records: tuple[EmbeddingRecord, ...]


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
    source_filename: str = "book.pdf",
    page_start: int = 1,
    page_end: int = 1,
    heading_path: tuple[str, ...] = ("Chapter 1",),
    content_kind: ChunkContentKind = ChunkContentKind.PROSE,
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
        overlap_chars=0,
        source_pages=_source_pages(page_start, page_end),
    )


def _record_for_chunk(
    chunk: Chunk,
    vector: tuple[float, ...],
) -> EmbeddingRecord:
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
        vector=EmbeddingVector(vector),
    )


def _write_chunks(path: Path, chunks: Sequence[Chunk]) -> Path:
    path.write_text(
        "\n".join(chunk.model_dump_json() for chunk in chunks) + "\n",
        encoding="utf-8",
    )
    return path


def _write_records(path: Path, records: Sequence[EmbeddingRecord]) -> Path:
    path.write_text(
        "\n".join(record.model_dump_json() for record in records) + "\n",
        encoding="utf-8",
    )
    return path


def _write_manifest_data(path: Path, data: dict[str, object]) -> None:
    path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")


def _make_index(
    base_dir: Path,
    *,
    chunks: tuple[Chunk, ...] | None = None,
    vectors: tuple[tuple[float, ...], ...] | None = None,
) -> IndexFixture:
    base_dir.mkdir(parents=True, exist_ok=True)
    resolved_chunks = (
        chunks
        if chunks is not None
        else (
            _chunk("First synthetic chunk.", index=0, page_start=1, page_end=2),
            _chunk("Second synthetic chunk.", index=1, page_start=2, page_end=2),
        )
    )
    resolved_vectors = (
        vectors
        if vectors is not None
        else tuple((0.1 * (index + 1), 0.2 * (index + 1)) for index in range(len(resolved_chunks)))
    )
    chunks_path = _write_chunks(base_dir / "book.chunks.jsonl", resolved_chunks)
    records = tuple(
        _record_for_chunk(chunk, vector)
        for chunk, vector in zip(resolved_chunks, resolved_vectors, strict=True)
    )
    manifest = build_embedding_manifest(
        input_path=chunks_path,
        input_sha256=compute_input_file_sha256(chunks_path),
        chunks=resolved_chunks,
        records=records,
    )
    index_path = _write_records(base_dir / "book.embeddings.jsonl", records)
    manifest_path = manifest_path_for(index_path)
    write_embedding_manifest(manifest, manifest_path)
    return IndexFixture(
        chunks_path=chunks_path,
        index_path=index_path,
        manifest_path=manifest_path,
        chunks=resolved_chunks,
        records=records,
    )


def test_load_embedding_index_returns_immutable_validated_structures(
    tmp_path: Path,
) -> None:
    fixture = _make_index(tmp_path)
    before = {
        path: path.read_bytes()
        for path in (fixture.index_path, fixture.manifest_path, fixture.chunks_path)
    }

    metadata = inspect_embedding_index(fixture.index_path)
    loaded = load_embedding_index(fixture.index_path, fixture.chunks_path)

    assert metadata.manifest_path == fixture.manifest_path
    assert metadata.records == fixture.records
    assert loaded.index_path == fixture.index_path
    assert loaded.manifest_path == fixture.manifest_path
    assert loaded.chunks_path == fixture.chunks_path
    assert loaded.records == fixture.records
    assert loaded.chunks == fixture.chunks
    assert loaded.record_count == loaded.chunk_count == 2
    assert loaded.manifest.dimensions == 2
    assert isinstance(loaded.records, tuple)
    assert isinstance(loaded.chunks, tuple)
    assert not hasattr(loaded.records[0], "text")
    for path, content in before.items():
        assert path.read_bytes() == content

    with pytest.raises(ValidationError):
        loaded.manifest.provider = "other"  # type: ignore[misc]
    with pytest.raises(ValidationError):
        loaded.records[0].chunk_index = 99  # type: ignore[misc]
    with pytest.raises(AttributeError):
        loaded.records = ()  # type: ignore[misc]


def test_missing_index_manifest_and_chunk_source_raise_typed_not_found(
    tmp_path: Path,
) -> None:
    fixture = _make_index(tmp_path / "missing-manifest")
    fixture.manifest_path.unlink()

    with pytest.raises(EmbeddingIndexNotFoundError) as exc_info:
        inspect_embedding_index(fixture.index_path)
    assert exc_info.value.path == fixture.manifest_path
    assert "manifest does not exist" in str(exc_info.value)
    assert not fixture.manifest_path.exists()

    missing_index = tmp_path / "missing.embeddings.jsonl"
    with pytest.raises(EmbeddingIndexNotFoundError) as exc_info:
        load_embedding_index(missing_index, fixture.chunks_path)
    assert exc_info.value.path == missing_index

    second = _make_index(tmp_path / "missing-chunks")
    second.chunks_path.unlink()
    before = (second.index_path.read_bytes(), second.manifest_path.read_bytes())
    with pytest.raises(EmbeddingIndexNotFoundError) as exc_info:
        load_embedding_index(second.index_path, second.chunks_path)
    assert exc_info.value.path == second.chunks_path
    assert (second.index_path.read_bytes(), second.manifest_path.read_bytes()) == before


def test_inspect_does_not_require_chunk_source(tmp_path: Path) -> None:
    fixture = _make_index(tmp_path)
    fixture.chunks_path.unlink()

    metadata = inspect_embedding_index(fixture.index_path)

    assert metadata.record_count == 2
    assert not fixture.chunks_path.exists()


def test_loader_rejects_symlinks_directories_fifos_and_other_non_regular_files(
    tmp_path: Path,
) -> None:
    fixture = _make_index(tmp_path / "valid")
    valid_index = fixture.index_path
    valid_manifest = fixture.manifest_path
    valid_chunks = fixture.chunks_path

    index_link = tmp_path / "index-link.embeddings.jsonl"
    index_link.symlink_to(valid_index)
    manifest_link = manifest_path_for(index_link)
    manifest_link.write_bytes(valid_manifest.read_bytes())
    with pytest.raises(EmbeddingIndexValidationError, match="symbolic link"):
        inspect_embedding_index(index_link)
    assert valid_index.is_file() and valid_manifest.is_file()

    index_dir = tmp_path / "index-dir"
    index_dir.mkdir()
    with pytest.raises(EmbeddingIndexValidationError, match="directory"):
        inspect_embedding_index(index_dir)

    fifo_index = tmp_path / "index.fifo"
    if hasattr(os, "mkfifo"):
        os.mkfifo(fifo_index)
        with pytest.raises(EmbeddingIndexValidationError, match="not a regular file"):
            inspect_embedding_index(fifo_index)

    valid_copy = _make_index(tmp_path / "manifest-link")
    linked_index = tmp_path / "link-manifest.embeddings.jsonl"
    linked_index.write_bytes(valid_copy.index_path.read_bytes())
    link_manifest = manifest_path_for(linked_index)
    link_manifest.symlink_to(valid_copy.manifest_path)
    with pytest.raises(EmbeddingIndexValidationError, match="symbolic link"):
        inspect_embedding_index(linked_index)

    dir_manifest_index = tmp_path / "dir-manifest.embeddings.jsonl"
    dir_manifest_index.write_bytes(valid_index.read_bytes())
    manifest_path_for(dir_manifest_index).mkdir()
    with pytest.raises(EmbeddingIndexValidationError, match="directory"):
        inspect_embedding_index(dir_manifest_index)

    chunk_link = tmp_path / "chunks-link.jsonl"
    chunk_link.symlink_to(valid_chunks)
    with pytest.raises(EmbeddingIndexValidationError, match="symbolic link"):
        load_embedding_index(valid_index, chunk_link)

    chunk_dir = tmp_path / "chunks-dir"
    chunk_dir.mkdir()
    with pytest.raises(EmbeddingIndexValidationError, match="directory"):
        load_embedding_index(valid_index, chunk_dir)

    if hasattr(os, "mkfifo"):
        chunk_fifo = tmp_path / "chunks.fifo"
        os.mkfifo(chunk_fifo)
        with pytest.raises(EmbeddingIndexValidationError, match="not a regular file"):
            load_embedding_index(valid_index, chunk_fifo)

    assert stat.S_ISREG(valid_index.lstat().st_mode)
    assert stat.S_ISREG(valid_manifest.lstat().st_mode)
    assert stat.S_ISREG(valid_chunks.lstat().st_mode)


@pytest.mark.parametrize(
    ("payload", "match"),
    [
        pytest.param(b"", "manifest is invalid", id="empty"),
        pytest.param(b"{not-json", "manifest is invalid", id="truncated"),
        pytest.param(b"\xff\xfe", "manifest is invalid", id="invalid-utf8"),
        pytest.param(
            json.dumps({"provider": _PROVIDER}).encode("utf-8"),
            "manifest is invalid",
            id="missing-required-fields",
        ),
    ],
)
def test_loader_rejects_malformed_manifest_without_modifying_it(
    tmp_path: Path,
    payload: bytes,
    match: str,
) -> None:
    fixture = _make_index(tmp_path)
    fixture.manifest_path.write_bytes(payload)
    before = fixture.manifest_path.read_bytes()

    with pytest.raises(EmbeddingIndexValidationError, match=match) as exc_info:
        inspect_embedding_index(fixture.index_path)

    assert exc_info.value.path == fixture.manifest_path
    assert fixture.manifest_path.read_bytes() == before


def test_loader_rejects_malformed_or_duplicate_embedding_records(
    tmp_path: Path,
) -> None:
    fixture = _make_index(tmp_path / "malformed")
    fixture.index_path.write_text(
        fixture.index_path.read_text(encoding="utf-8") + '{"chunk_id": "incomplete',
        encoding="utf-8",
    )
    before = fixture.index_path.read_bytes()

    with pytest.raises(EmbeddingIndexValidationError, match="embedding records are invalid"):
        inspect_embedding_index(fixture.index_path)
    assert fixture.index_path.read_bytes() == before

    duplicate = _make_index(tmp_path / "duplicate")
    _write_records(duplicate.index_path, (duplicate.records[0], duplicate.records[0]))
    with pytest.raises(EmbeddingIndexValidationError, match="duplicate chunk_id") as exc_info:
        inspect_embedding_index(duplicate.index_path)
    assert exc_info.value.path == duplicate.index_path


@pytest.mark.parametrize(
    ("update", "expected"),
    [
        pytest.param(
            {"provider": "other-provider"},
            "index record provider mismatch",
            id="provider",
        ),
        pytest.param(
            {"requested_model": "other/model"},
            "index record requested_model mismatch",
            id="model",
        ),
        pytest.param(
            {"returned_model": "other/model"},
            "index record returned_model mismatch",
            id="returned",
        ),
        pytest.param({"embedding_version": "0"}, "embedding_version mismatch", id="version"),
        pytest.param({"dimensions": 3}, "index record dimensions mismatch", id="dimensions"),
        pytest.param(
            {"record_count": 3, "input_chunk_count": 3},
            "record_count mismatch",
            id="record-count",
        ),
    ],
)
def test_metadata_loader_rejects_manifest_record_incompatibilities(
    tmp_path: Path,
    update: dict[str, object],
    expected: str,
) -> None:
    fixture = _make_index(tmp_path)
    manifest = inspect_embedding_index(fixture.index_path).manifest
    data = manifest.model_dump(mode="json")
    data.update(update)
    _write_manifest_data(fixture.manifest_path, data)
    before = fixture.manifest_path.read_bytes()

    with pytest.raises(EmbeddingIndexIncompatibleError, match=expected) as exc_info:
        inspect_embedding_index(fixture.index_path)

    assert expected in exc_info.value.mismatches
    assert fixture.manifest_path.read_bytes() == before


def test_full_loader_rejects_input_hash_and_chunk_count_incompatibilities(
    tmp_path: Path,
) -> None:
    fixture = _make_index(tmp_path / "hash")
    fixture.chunks_path.write_bytes(fixture.chunks_path.read_bytes() + b"\n")
    with pytest.raises(EmbeddingIndexIncompatibleError, match="input_sha256 mismatch"):
        load_embedding_index(fixture.index_path, fixture.chunks_path)

    extra_chunk = _chunk("Third synthetic chunk.", index=2)
    second = _make_index(tmp_path / "count")
    with pytest.raises(EmbeddingIndexIncompatibleError, match="record_count mismatch"):
        load_embedding_index(
            second.index_path,
            _write_chunks(tmp_path / "extra.chunks.jsonl", (*second.chunks, extra_chunk)),
        )


def test_full_loader_rejects_provenance_order_and_identity_mismatches(
    tmp_path: Path,
) -> None:
    fixture = _make_index(tmp_path / "provenance")
    altered = fixture.records[0].model_copy(update={"heading_path": ("Altered heading",)})
    _write_records(fixture.index_path, (altered, fixture.records[1]))
    with pytest.raises(EmbeddingIndexIncompatibleError, match="index record heading_path mismatch"):
        load_embedding_index(fixture.index_path, fixture.chunks_path)

    order = _make_index(tmp_path / "order")
    _write_records(order.index_path, (order.records[1], order.records[0]))
    with pytest.raises(EmbeddingIndexIncompatibleError, match="record chunk order mismatch"):
        load_embedding_index(order.index_path, order.chunks_path)

    missing = _make_index(tmp_path / "missing-id")
    replacement_chunk = _chunk("Different replacement chunk.", index=0, page_start=1, page_end=1)
    replacement_chunks = _write_chunks(
        missing.chunks_path,
        (replacement_chunk, missing.chunks[1]),
    )
    with pytest.raises(EmbeddingIndexIncompatibleError, match="index record chunk_id mismatch"):
        load_embedding_index(missing.index_path, replacement_chunks)


def test_failed_loader_does_not_repair_or_modify_files(tmp_path: Path) -> None:
    fixture = _make_index(tmp_path)
    data = inspect_embedding_index(fixture.index_path).manifest.model_dump(mode="json")
    data["provider"] = "other-provider"
    _write_manifest_data(fixture.manifest_path, data)
    before = {
        path: path.read_bytes()
        for path in (fixture.index_path, fixture.manifest_path, fixture.chunks_path)
    }

    with pytest.raises(EmbeddingIndexIncompatibleError):
        load_embedding_index(fixture.index_path, fixture.chunks_path)

    for path, content in before.items():
        assert path.read_bytes() == content
    assert sorted(path.name for path in tmp_path.iterdir()) == [
        "book.chunks.jsonl",
        "book.embeddings.jsonl",
        "book.embeddings.jsonl.manifest.json",
    ]
