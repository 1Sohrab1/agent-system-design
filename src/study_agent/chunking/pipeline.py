"""Chunk orchestration, JSONL persistence, and public in-memory API."""

from __future__ import annotations

import os
import re
import tempfile
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path
from typing import TextIO

from pydantic import ValidationError

from study_agent.chunking.errors import (
    ChunkingInputError,
    ChunksOutputExistsError,
    ChunksOutputPathError,
)
from study_agent.chunking.models import (
    Chunk,
    ChunkingConfig,
    ChunkingStatistics,
    ChunkingWarning,
)
from study_agent.chunking.splitter import CHUNKING_VERSION, build_chunks, make_chunk_id
from study_agent.chunking.structure import parse_pages
from study_agent.cleaning.errors import CleaningError
from study_agent.cleaning.models import CleanedPage
from study_agent.cleaning.pipeline import read_cleaned_pages

_PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_PROCESSED_DIR = _PROJECT_ROOT / "data" / "processed"
_SLUG_PATTERN = re.compile(r"[^a-z0-9]+")


@dataclass(frozen=True)
class ChunkingResult:
    """In-memory result for one validated batch of cleaned pages."""

    chunks: tuple[Chunk, ...]
    warnings: tuple[ChunkingWarning, ...]
    skipped_empty_pages: tuple[int, ...]


@dataclass(frozen=True)
class ChunkingRun:
    """Summary of one cleaned-JSONL to chunks-JSONL run."""

    input_path: Path
    output_path: Path
    chunks: tuple[Chunk, ...]
    statistics: ChunkingStatistics
    warnings: tuple[ChunkingWarning, ...]
    skipped_empty_pages: tuple[int, ...]


def chunk_pages(
    pages: Sequence[CleanedPage],
    *,
    config: ChunkingConfig | None = None,
) -> ChunkingResult:
    """Chunk an ordered batch of cleaned pages deterministically."""

    settings = config if config is not None else ChunkingConfig()
    page_list = tuple(pages)
    _validate_pages(page_list)
    document = parse_pages(
        page_list,
        include_running_headers=settings.include_running_headers,
    )
    if not document.units:
        raise ValueError("pages contain no chunkable text")

    chunks = build_chunks(document, page_list, settings)
    if not chunks:
        raise ValueError("pages produced no chunks")
    return ChunkingResult(
        chunks=chunks,
        warnings=document.warnings,
        skipped_empty_pages=document.skipped_empty_pages,
    )


def summarize(
    chunks: Sequence[Chunk],
    *,
    page_count: int,
    warnings: Sequence[ChunkingWarning] = (),
) -> ChunkingStatistics:
    """Aggregate chunk sizes and page-spanning counts for one run."""

    lengths = [chunk.char_count for chunk in chunks]
    return ChunkingStatistics(
        page_count=page_count,
        chunk_count=len(chunks),
        total_chars=sum(lengths),
        min_chunk_chars=min(lengths) if lengths else 0,
        max_chunk_chars=max(lengths) if lengths else 0,
        mean_chunk_chars=(sum(lengths) / len(lengths)) if lengths else 0.0,
        chunks_spanning_pages=sum(1 for chunk in chunks if chunk.page_start != chunk.page_end),
        warning_count=len(warnings),
    )


def default_chunks_output_path(
    pages: Sequence[CleanedPage],
    *,
    output_dir: Path = DEFAULT_PROCESSED_DIR,
) -> Path:
    """Return the predictable chunks JSONL path for one source PDF."""

    if not pages:
        raise ValueError("pages must contain at least one page")
    source_names = {page.source_filename for page in pages}
    if len(source_names) != 1:
        raise ValueError("pages must share a single source_filename")
    stem = _slugify(Path(next(iter(source_names))).stem)
    return output_dir / f"{stem}.chunks.jsonl"


def write_chunks(
    chunks: Iterable[Chunk],
    output_path: str | Path,
    *,
    output_dir: Path = DEFAULT_PROCESSED_DIR,
) -> Path:
    """Write chunks to a new JSONL file without overwriting or partial output."""

    chunk_list = tuple(chunks)
    if not chunk_list:
        raise ValueError("chunks must contain at least one chunk")

    directory = output_dir.resolve()
    destination = Path(output_path).resolve()
    if not destination.is_relative_to(directory):
        raise ChunksOutputPathError(destination, directory)
    if destination.exists():
        raise ChunksOutputExistsError(destination)

    directory.mkdir(parents=True, exist_ok=True)
    temp_path: Path | None = None
    try:
        descriptor, temp_name = tempfile.mkstemp(
            dir=directory,
            prefix=f".{destination.name}.",
            suffix=".tmp",
        )
        temp_path = Path(temp_name)
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="\n") as handle:
            _write_chunks_jsonl(handle, chunk_list)
            handle.flush()
            os.fsync(handle.fileno())

        try:
            os.link(temp_path, destination)
        except FileExistsError as exc:
            raise ChunksOutputExistsError(destination) from exc
        return destination
    finally:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)


def chunk_jsonl(
    input_path: str | Path,
    *,
    output_path: Path | None = None,
    output_dir: Path = DEFAULT_PROCESSED_DIR,
    config: ChunkingConfig | None = None,
) -> ChunkingRun:
    """Read cleaned JSONL, chunk it, and write a separate chunks JSONL file."""

    source_path = Path(input_path)
    try:
        cleaned_pages = read_cleaned_pages(source_path)
    except (CleaningError, OSError, UnicodeError) as exc:
        raise ChunkingInputError(source_path, str(exc)) from exc

    if not cleaned_pages:
        raise ChunkingInputError(source_path, "input contains no cleaned page records")

    try:
        result = chunk_pages(cleaned_pages, config=config)
    except ValueError as exc:
        raise ChunkingInputError(source_path, str(exc)) from exc

    if output_path is None:
        try:
            destination = default_chunks_output_path(cleaned_pages, output_dir=output_dir)
        except ValueError as exc:
            raise ChunkingInputError(source_path, str(exc)) from exc
    else:
        destination = output_path

    written = write_chunks(result.chunks, destination, output_dir=output_dir)
    return ChunkingRun(
        input_path=source_path,
        output_path=written,
        chunks=result.chunks,
        statistics=summarize(
            result.chunks,
            page_count=len(cleaned_pages),
            warnings=result.warnings,
        ),
        warnings=result.warnings,
        skipped_empty_pages=result.skipped_empty_pages,
    )


def parse_chunks_jsonl(
    payload: str | bytes,
    *,
    source_path: str | Path,
) -> tuple[Chunk, ...]:
    """Parse and validate chunks from an in-memory JSONL snapshot."""

    output_path = Path(source_path)
    if isinstance(payload, bytes):
        raw_lines: Sequence[str | bytes] = payload.split(b"\n")
    elif isinstance(payload, str):
        raw_lines = payload.split("\n")
    else:
        raise ChunkingInputError(output_path, "chunk JSONL content must be str or bytes")

    chunks: list[Chunk] = []
    seen_ids: set[str] = set()
    seen_indexes: set[int] = set()

    for line_number, raw_line in enumerate(raw_lines, start=1):
        if isinstance(raw_line, bytes):
            try:
                line = raw_line.decode("utf-8")
            except UnicodeDecodeError as exc:
                raise ChunkingInputError(output_path, str(exc)) from exc
        else:
            line = raw_line
        if not line.strip():
            continue
        try:
            chunk = Chunk.model_validate_json(line)
        except ValidationError as exc:
            raise ChunkingInputError(
                output_path,
                f"line {line_number} is not a valid chunk record",
            ) from exc
        if chunk.chunk_id in seen_ids:
            raise ChunkingInputError(
                output_path,
                f"duplicate chunk ID {chunk.chunk_id}",
            )
        if chunk.chunk_index in seen_indexes:
            raise ChunkingInputError(
                output_path,
                f"duplicate chunk index {chunk.chunk_index}",
            )
        if chunk.chunk_index != len(chunks):
            raise ChunkingInputError(
                output_path,
                f"chunk index {chunk.chunk_index} is out of sequence",
            )
        if chunk.chunking_version != CHUNKING_VERSION:
            raise ChunkingInputError(
                output_path,
                f"unsupported chunking version {chunk.chunking_version!r}",
            )
        expected_id = make_chunk_id(
            source_filename=chunk.source_filename,
            page_start=chunk.page_start,
            page_end=chunk.page_end,
            first_line_start=chunk.source_pages[0].line_start,
            text=chunk.text,
            chunking_version=chunk.chunking_version,
        )
        if chunk.chunk_id != expected_id:
            raise ChunkingInputError(
                output_path,
                f"chunk ID does not match its content on line {line_number}",
            )
        seen_ids.add(chunk.chunk_id)
        seen_indexes.add(chunk.chunk_index)
        chunks.append(chunk)

    if not chunks:
        raise ChunkingInputError(output_path, "input contains no chunk records")
    source_names = {chunk.source_filename for chunk in chunks}
    if len(source_names) != 1:
        raise ChunkingInputError(output_path, "chunks must share a single source_filename")
    return tuple(chunks)


def read_chunks(path: str | Path) -> tuple[Chunk, ...]:
    """Read and validate a chunks JSONL file from one byte snapshot."""

    output_path = Path(path)
    try:
        payload = output_path.read_bytes()
    except (OSError, UnicodeError) as exc:
        raise ChunkingInputError(output_path, str(exc)) from exc
    return parse_chunks_jsonl(payload, source_path=output_path)


def _validate_pages(pages: Sequence[CleanedPage]) -> None:
    if not pages:
        raise ValueError("pages must contain at least one page")
    source_names = {page.source_filename for page in pages}
    if len(source_names) != 1:
        raise ValueError("pages must share a single source_filename")
    page_numbers = tuple(page.page_number for page in pages)
    for previous, current in pairwise(page_numbers):
        if previous >= current:
            raise ValueError("page numbers must be unique and strictly increasing")


def _write_chunks_jsonl(handle: TextIO, chunks: Sequence[Chunk]) -> None:
    for chunk in chunks:
        handle.write(chunk.model_dump_json() + "\n")


def _slugify(value: str) -> str:
    slug = _SLUG_PATTERN.sub("-", value.lower()).strip("-")
    return slug or "document"
