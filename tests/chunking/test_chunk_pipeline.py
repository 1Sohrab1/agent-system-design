from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path

import pytest

from study_agent.chunking import (
    ChunkingConfig,
    ChunkingInputError,
    ChunksOutputExistsError,
    ChunksOutputPathError,
    chunk_jsonl,
    chunk_pages,
    default_chunks_output_path,
    read_chunks,
    write_chunks,
)
from study_agent.cleaning import CleaningError
from study_agent.cleaning.models import CleanedPage

PageFactory = Callable[..., CleanedPage]
PagesFactory = Callable[..., tuple[CleanedPage, ...]]


def _config(**kwargs: int) -> ChunkingConfig:
    defaults = {"target_chars": 300, "max_chars": 400, "min_chars": 100, "overlap_chars": 0}
    defaults.update(kwargs)
    return ChunkingConfig(**defaults)


def _write_cleaned_jsonl(path: Path, pages: tuple[CleanedPage, ...]) -> Path:
    path.write_text(
        "\n".join(page.model_dump_json() for page in pages) + "\n",
        encoding="utf-8",
    )
    return path


def test_default_chunks_output_path(make_pages: PagesFactory) -> None:
    pages = make_pages("Body text.", source_filename="Circuit Design with VHDL.pdf")

    path = default_chunks_output_path(pages, output_dir=Path("/tmp/processed"))

    assert path == Path("/tmp/processed/circuit-design-with-vhdl.chunks.jsonl")


def test_chunk_jsonl_writes_separate_output_and_round_trips(
    make_pages: PagesFactory,
    tmp_path: Path,
) -> None:
    pages = make_pages("First page.\n\n1  LIBRARY ieee;", "Second page.")
    source = _write_cleaned_jsonl(tmp_path / "book.cleaned.jsonl", pages)
    source_before = source.read_bytes()

    run = chunk_jsonl(source, output_dir=tmp_path, config=_config())
    records = read_chunks(run.output_path)

    assert run.output_path == tmp_path / "book.chunks.jsonl"
    assert run.output_path.exists()
    assert source.read_bytes() == source_before
    assert tuple(records) == run.chunks
    assert run.statistics.page_count == 2
    assert run.statistics.chunk_count == len(run.chunks)


def test_existing_chunks_output_is_not_overwritten(
    make_pages: PagesFactory,
    tmp_path: Path,
) -> None:
    pages = make_pages("Body text.")
    source = _write_cleaned_jsonl(tmp_path / "book.cleaned.jsonl", pages)
    destination = tmp_path / "book.chunks.jsonl"
    destination.write_text("existing\n", encoding="utf-8")

    with pytest.raises(ChunksOutputExistsError):
        chunk_jsonl(source, output_dir=tmp_path, config=_config())

    assert destination.read_text(encoding="utf-8") == "existing\n"


def test_output_path_must_stay_inside_output_dir(
    make_pages: PagesFactory,
    tmp_path: Path,
) -> None:
    pages = chunk_pages(make_pages("Body text."), config=_config()).chunks

    with pytest.raises(ChunksOutputPathError):
        write_chunks(
            pages,
            tmp_path.parent / "outside.chunks.jsonl",
            output_dir=tmp_path,
        )


def test_write_failure_cleans_temporary_file(
    monkeypatch: pytest.MonkeyPatch,
    make_pages: PagesFactory,
    tmp_path: Path,
) -> None:
    chunks = chunk_pages(make_pages("Body text."), config=_config()).chunks
    destination = tmp_path / "book.chunks.jsonl"

    def fail(_handle: object, _chunks: object) -> None:
        raise OSError("disk full")

    monkeypatch.setattr("study_agent.chunking.pipeline._write_chunks_jsonl", fail)

    with pytest.raises(OSError, match="disk full"):
        write_chunks(chunks, destination, output_dir=tmp_path)

    assert destination.exists() is False
    assert list(tmp_path.glob(".*.tmp")) == []


def test_write_chunks_rejects_empty_iterable(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="at least one"):
        write_chunks([], tmp_path / "book.chunks.jsonl", output_dir=tmp_path)


def test_chunk_jsonl_rejects_missing_input(tmp_path: Path) -> None:
    with pytest.raises(ChunkingInputError) as exc_info:
        chunk_jsonl(tmp_path / "missing.cleaned.jsonl", output_dir=tmp_path)

    cause = exc_info.value.__cause__
    assert isinstance(cause, CleaningError)
    assert isinstance(cause.__cause__, FileNotFoundError)


def test_chunk_jsonl_rejects_empty_input(tmp_path: Path) -> None:
    source = tmp_path / "empty.cleaned.jsonl"
    source.write_text("", encoding="utf-8")

    with pytest.raises(ChunkingInputError, match="no cleaned page records"):
        chunk_jsonl(source, output_dir=tmp_path)


def test_chunk_jsonl_rejects_invalid_utf8(tmp_path: Path) -> None:
    source = tmp_path / "bad.cleaned.jsonl"
    source.write_bytes(b"\xff\xfe\n")

    with pytest.raises(ChunkingInputError) as exc_info:
        chunk_jsonl(source, output_dir=tmp_path)

    cause = exc_info.value.__cause__
    assert isinstance(cause, CleaningError)
    assert isinstance(cause.__cause__, UnicodeDecodeError)


def test_chunk_pages_rejects_mixed_sources(
    make_pages: PagesFactory,
) -> None:
    pages = make_pages("Body text.")
    other = make_pages("Other text.")[0].model_copy(update={"source_filename": "other.pdf"})

    with pytest.raises(ValueError, match="single source_filename"):
        chunk_pages((*pages, other), config=_config())


def test_chunk_pages_rejects_unsorted_page_numbers(
    make_pages: PagesFactory,
) -> None:
    pages = make_pages("First.", "Second.", start_page=2)
    reversed_pages = (pages[1], pages[0])

    with pytest.raises(ValueError, match="strictly increasing"):
        chunk_pages(reversed_pages, config=_config())


def test_read_chunks_rejects_empty_file(tmp_path: Path) -> None:
    path = tmp_path / "chunks.jsonl"
    path.write_text("", encoding="utf-8")

    with pytest.raises(ChunkingInputError, match="no chunk records"):
        read_chunks(path)


def test_read_chunks_rejects_invalid_utf8(tmp_path: Path) -> None:
    path = tmp_path / "chunks.jsonl"
    path.write_bytes(b"\xff\xfe\n")

    with pytest.raises(ChunkingInputError) as exc_info:
        read_chunks(path)

    assert isinstance(exc_info.value.__cause__, UnicodeDecodeError | UnicodeError)


def test_read_chunks_rejects_corrupt_record(
    make_pages: PagesFactory,
    tmp_path: Path,
) -> None:
    run = chunk_jsonl(
        _write_cleaned_jsonl(tmp_path / "book.cleaned.jsonl", make_pages("Body text.")),
        output_dir=tmp_path,
        config=_config(),
    )
    lines = run.output_path.read_text(encoding="utf-8").splitlines()
    lines[0] = "{not json}"
    run.output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    with pytest.raises(ChunkingInputError, match="valid chunk record"):
        read_chunks(run.output_path)


def test_read_chunks_rejects_duplicate_ids(
    make_pages: PagesFactory,
    tmp_path: Path,
) -> None:
    run = chunk_jsonl(
        _write_cleaned_jsonl(tmp_path / "book.cleaned.jsonl", make_pages("Body text.")),
        output_dir=tmp_path,
        config=_config(),
    )
    line = run.output_path.read_text(encoding="utf-8").splitlines()[0]
    run.output_path.write_text(f"{line}\n{line}\n", encoding="utf-8")

    with pytest.raises(ChunkingInputError, match="duplicate chunk ID"):
        read_chunks(run.output_path)


def test_read_chunks_rejects_tampered_id(
    make_pages: PagesFactory,
    tmp_path: Path,
) -> None:
    run = chunk_jsonl(
        _write_cleaned_jsonl(tmp_path / "book.cleaned.jsonl", make_pages("Body text.")),
        output_dir=tmp_path,
        config=_config(),
    )
    record = json.loads(run.output_path.read_text(encoding="utf-8").splitlines()[0])
    record["chunk_id"] = "0" * 64
    run.output_path.write_text(json.dumps(record) + "\n", encoding="utf-8")

    with pytest.raises(ChunkingInputError, match="does not match"):
        read_chunks(run.output_path)


def test_chunk_jsonl_is_byte_deterministic(
    make_pages: PagesFactory,
    tmp_path: Path,
) -> None:
    source = _write_cleaned_jsonl(
        tmp_path / "book.cleaned.jsonl",
        make_pages("First paragraph.\n\nSecond paragraph."),
    )
    first_dir = tmp_path / "first"
    second_dir = tmp_path / "second"
    first_dir.mkdir()
    second_dir.mkdir()

    first = chunk_jsonl(source, output_dir=first_dir, config=_config())
    second = chunk_jsonl(source, output_dir=second_dir, config=_config())

    assert first.output_path.read_bytes() == second.output_path.read_bytes()
