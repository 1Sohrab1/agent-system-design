from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import pytest
from pydantic import ValidationError

from study_agent.chunking import (
    Chunk,
    ChunkContentKind,
    ChunkingInputError,
    ChunkSourcePage,
)
from study_agent.chunking.splitter import CHUNKING_VERSION, make_chunk_id
from study_agent.embeddings import (
    EmbeddingInputError,
    read_embedding_chunk_snapshot,
    read_embedding_chunks,
)


def _source_page() -> ChunkSourcePage:
    return ChunkSourcePage(
        page_number=1,
        source_raw_sha256="a" * 64,
        line_start=1,
        line_end=1,
        char_start=0,
        char_end=1,
        extraction_warnings=(),
        cleaning_warnings=(),
    )


def _chunk(
    text: str,
    *,
    index: int = 0,
    source_filename: str = "book.pdf",
    chunking_version: str = CHUNKING_VERSION,
) -> Chunk:
    return Chunk(
        chunk_id=make_chunk_id(
            source_filename=source_filename,
            page_start=1,
            page_end=1,
            first_line_start=1,
            text=text,
            chunking_version=chunking_version,
        ),
        chunk_index=index,
        chunking_version=chunking_version,
        source_filename=source_filename,
        page_start=1,
        page_end=1,
        text=text,
        char_count=len(text),
        content_kind=ChunkContentKind.PROSE,
        heading_path=(),
        overlap_chars=0,
        source_pages=(_source_page(),),
    )


def _write_chunks(path: Path, chunks: tuple[Chunk, ...], *, final_newline: bool = True) -> Path:
    content = "\n".join(chunk.model_dump_json() for chunk in chunks)
    if final_newline:
        content += "\n"
    path.write_text(content, encoding="utf-8")
    return path


def test_read_embedding_chunks_reads_one_valid_record(tmp_path: Path) -> None:
    chunk = _chunk("Synthetic chunk text.")
    path = _write_chunks(tmp_path / "book.chunks.jsonl", (chunk,))
    before = path.read_bytes()

    records = read_embedding_chunks(path)

    assert records == (chunk,)
    assert path.read_bytes() == before


def test_read_embedding_chunks_accepts_string_path(tmp_path: Path) -> None:
    chunk = _chunk("String path chunk.")
    path = _write_chunks(tmp_path / "book.chunks.jsonl", (chunk,))

    assert read_embedding_chunks(str(path)) == (chunk,)


def test_read_embedding_chunks_preserves_record_order(tmp_path: Path) -> None:
    chunks = tuple(_chunk(f"Synthetic chunk {index}.", index=index) for index in range(3))
    path = _write_chunks(tmp_path / "book.chunks.jsonl", chunks)

    records = read_embedding_chunks(path)

    assert records == chunks
    assert [record.chunk_index for record in records] == [0, 1, 2]


def test_read_embedding_chunk_snapshot_preserves_unicode_line_separators(
    tmp_path: Path,
) -> None:
    chunks = (
        _chunk("before\u2028middle\u0085after", index=0),
        _chunk("second\u2028record\u0085end", index=1),
    )
    path = _write_chunks(tmp_path / "book.chunks.jsonl", chunks)
    payload = path.read_bytes()
    assert "\u2028".encode() in payload
    assert "\u0085".encode() in payload

    snapshot = read_embedding_chunk_snapshot(path)

    assert snapshot.chunks == chunks
    assert snapshot.chunks[0].text == "before\u2028middle\u0085after"
    assert snapshot.chunks[1].text == "second\u2028record\u0085end"
    assert snapshot.input_sha256 == hashlib.sha256(payload).hexdigest()


def test_read_embedding_chunks_returns_immutable_tuple(tmp_path: Path) -> None:
    chunk = _chunk("Immutable result.")
    path = _write_chunks(tmp_path / "book.chunks.jsonl", (chunk,))

    records = read_embedding_chunks(path)

    assert isinstance(records, tuple)
    with pytest.raises(TypeError):
        records[0] = chunk  # type: ignore[index]


def test_read_embedding_chunks_ignores_blank_lines(tmp_path: Path) -> None:
    first = _chunk("First synthetic chunk.", index=0)
    second = _chunk("Second synthetic chunk.", index=1)
    path = tmp_path / "book.chunks.jsonl"
    path.write_text(
        f"\n{first.model_dump_json()}\n   \n\t\n{second.model_dump_json()}\n\n",
        encoding="utf-8",
    )

    assert read_embedding_chunks(path) == (first, second)


def test_read_embedding_chunks_reads_json_without_final_newline(tmp_path: Path) -> None:
    chunk = _chunk("No final newline.")
    path = _write_chunks(
        tmp_path / "book.chunks.jsonl",
        (chunk,),
        final_newline=False,
    )

    assert read_embedding_chunks(path) == (chunk,)


def test_read_embedding_chunks_rejects_missing_file_without_creating_it(
    tmp_path: Path,
) -> None:
    path = tmp_path / "missing.chunks.jsonl"

    with pytest.raises(EmbeddingInputError, match="does not exist") as exc_info:
        read_embedding_chunks(path)

    assert exc_info.value.path == path
    assert isinstance(exc_info.value.__cause__, FileNotFoundError)
    assert not path.exists()
    assert list(tmp_path.iterdir()) == []


def test_read_embedding_chunks_rejects_directory(tmp_path: Path) -> None:
    with pytest.raises(EmbeddingInputError, match="is a directory") as exc_info:
        read_embedding_chunks(tmp_path)

    assert exc_info.value.path == tmp_path


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="mkfifo is not available")
def test_read_embedding_chunks_rejects_non_regular_file(tmp_path: Path) -> None:
    fifo_path = tmp_path / "chunks.fifo"
    os.mkfifo(fifo_path)

    with pytest.raises(EmbeddingInputError, match="not a regular file") as exc_info:
        read_embedding_chunks(fifo_path)

    assert exc_info.value.path == fifo_path


def test_read_embedding_chunks_rejects_invalid_path_type() -> None:
    with pytest.raises(EmbeddingInputError, match="string or Path") as exc_info:
        read_embedding_chunks(123)  # type: ignore[arg-type]

    assert isinstance(exc_info.value.__cause__, TypeError)


def test_read_embedding_chunks_rejects_path_with_null_character() -> None:
    path = Path("synthetic\0chunks.jsonl")

    with pytest.raises(EmbeddingInputError, match="path is invalid") as exc_info:
        read_embedding_chunks(path)

    assert exc_info.value.path == path
    assert exc_info.value.detail == "chunk input path is invalid"
    assert isinstance(exc_info.value.__cause__, ValueError)


def test_read_embedding_chunks_translates_stat_oserror(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    path = tmp_path / "chunks.jsonl"

    def fail_stat(_self: Path) -> os.stat_result:
        raise PermissionError(13, "Permission denied", str(path))

    monkeypatch.setattr(Path, "stat", fail_stat)

    with pytest.raises(EmbeddingInputError, match="cannot inspect chunk input path") as exc:
        read_embedding_chunks(path)

    error = exc.value
    assert error.path == path
    assert error.detail == "cannot inspect chunk input path (PermissionError)"
    assert isinstance(error.__cause__, PermissionError)


@pytest.mark.parametrize("content", ["", "\n", "  \n\t\n"])
def test_read_embedding_chunks_rejects_empty_or_blank_input(
    tmp_path: Path,
    content: str,
) -> None:
    path = tmp_path / "empty.chunks.jsonl"
    path.write_text(content, encoding="utf-8")

    with pytest.raises(EmbeddingInputError, match="no chunk records"):
        read_embedding_chunks(path)


def test_read_embedding_chunks_reports_malformed_json_line_without_raw_content(
    tmp_path: Path,
) -> None:
    valid = _chunk("Valid first line.")
    secret = "MALFORMED_RAW_JSON_SECRET"
    path = tmp_path / "book.chunks.jsonl"
    path.write_text(
        f'{valid.model_dump_json()}\n{{"text": "{secret}\n',
        encoding="utf-8",
    )

    with pytest.raises(EmbeddingInputError, match="line 2 is not a valid chunk record") as exc:
        read_embedding_chunks(path)

    error = exc.value
    assert secret not in str(error)
    assert secret not in error.detail
    assert isinstance(error.__cause__, ChunkingInputError)
    assert isinstance(error.__cause__.__cause__, ValidationError)


@pytest.mark.parametrize(
    "mutation",
    [
        pytest.param(lambda record: record.pop("text"), id="missing-field"),
        pytest.param(lambda record: record.update(content_kind="table"), id="content-kind"),
        pytest.param(lambda record: record.update(char_count="one"), id="field-type"),
    ],
)
def test_read_embedding_chunks_rejects_invalid_record(
    tmp_path: Path,
    mutation: object,
) -> None:
    record = json.loads(_chunk("Synthetic record.").model_dump_json())
    assert callable(mutation)
    mutation(record)
    path = tmp_path / "invalid.chunks.jsonl"
    path.write_text(json.dumps(record) + "\n", encoding="utf-8")

    with pytest.raises(EmbeddingInputError, match="line 1 is not a valid chunk record") as exc:
        read_embedding_chunks(path)

    assert isinstance(exc.value.__cause__, ChunkingInputError)
    assert isinstance(exc.value.__cause__.__cause__, ValidationError)


def test_read_embedding_chunks_rejects_tampered_chunk_id(tmp_path: Path) -> None:
    record = json.loads(_chunk("Tampered identity.").model_dump_json())
    record["chunk_id"] = "0" * 64
    path = tmp_path / "tampered.chunks.jsonl"
    path.write_text(json.dumps(record) + "\n", encoding="utf-8")

    with pytest.raises(EmbeddingInputError, match="does not match its content on line 1"):
        read_embedding_chunks(path)


def test_read_embedding_chunks_rejects_unsupported_chunking_version(tmp_path: Path) -> None:
    chunk = _chunk("Future version.", chunking_version="2")
    path = _write_chunks(tmp_path / "version.chunks.jsonl", (chunk,))

    with pytest.raises(EmbeddingInputError, match="unsupported chunking version '2'"):
        read_embedding_chunks(path)


def test_read_embedding_chunks_rejects_mixed_source_filenames(tmp_path: Path) -> None:
    first = _chunk("First source.", index=0, source_filename="first.pdf")
    second = _chunk("Second source.", index=1, source_filename="second.pdf")
    path = _write_chunks(tmp_path / "mixed.chunks.jsonl", (first, second))

    with pytest.raises(EmbeddingInputError, match="single source_filename"):
        read_embedding_chunks(path)


def test_read_embedding_chunks_rejects_duplicate_chunk_ids(tmp_path: Path) -> None:
    chunk = _chunk("Duplicate identity.")
    line = chunk.model_dump_json()
    path = tmp_path / "duplicate-id.chunks.jsonl"
    path.write_text(f"{line}\n{line}\n", encoding="utf-8")

    with pytest.raises(EmbeddingInputError, match="duplicate chunk ID"):
        read_embedding_chunks(path)


def test_read_embedding_chunks_rejects_duplicate_chunk_indexes(tmp_path: Path) -> None:
    first = _chunk("First chunk.", index=0)
    second = _chunk("Second chunk with same index.", index=0)
    path = _write_chunks(tmp_path / "duplicate-index.chunks.jsonl", (first, second))

    with pytest.raises(EmbeddingInputError, match="duplicate chunk index 0"):
        read_embedding_chunks(path)


def test_read_embedding_chunks_rejects_out_of_sequence_indexes(tmp_path: Path) -> None:
    first = _chunk("First chunk.", index=0)
    second = _chunk("Second chunk.", index=2)
    path = _write_chunks(tmp_path / "sequence.chunks.jsonl", (first, second))

    with pytest.raises(EmbeddingInputError, match="chunk index 2 is out of sequence"):
        read_embedding_chunks(path)


def test_read_embedding_chunks_translates_invalid_utf8_and_preserves_cause(
    tmp_path: Path,
) -> None:
    path = tmp_path / "bad-utf8.chunks.jsonl"
    path.write_bytes(b"\xff\xfe\n")

    with pytest.raises(EmbeddingInputError, match="not valid UTF-8") as exc_info:
        read_embedding_chunks(path)

    error = exc_info.value
    assert error.detail == "chunk input is not valid UTF-8"
    assert isinstance(error.__cause__, ChunkingInputError)
    assert isinstance(error.__cause__.__cause__, UnicodeDecodeError)


def test_read_embedding_chunks_validation_error_does_not_expose_chunk_text(
    tmp_path: Path,
) -> None:
    secret = "SYNTHETIC_CHUNK_TEXT_SECRET"
    record = json.loads(_chunk(secret).model_dump_json())
    record["char_count"] = len(secret) + 1
    path = tmp_path / "secret.chunks.jsonl"
    path.write_text(json.dumps(record) + "\n", encoding="utf-8")

    with pytest.raises(EmbeddingInputError, match="line 1 is not a valid chunk record") as exc:
        read_embedding_chunks(path)

    assert secret not in str(exc.value)
    assert secret not in exc.value.detail


def test_read_embedding_chunks_translates_read_oserror_safely(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    path = _write_chunks(
        tmp_path / "unreadable.chunks.jsonl",
        (_chunk("Synthetic chunk."),),
    )

    def fail_read_bytes(_self: Path) -> bytes:
        raise PermissionError(13, "Permission denied", str(path))

    monkeypatch.setattr(Path, "read_bytes", fail_read_bytes)

    with pytest.raises(EmbeddingInputError) as exc_info:
        read_embedding_chunks(path)

    error = exc_info.value
    assert error.detail == "chunk input could not be read (PermissionError)"
    assert isinstance(error.__cause__, ChunkingInputError)
    assert isinstance(error.__cause__.__cause__, PermissionError)
