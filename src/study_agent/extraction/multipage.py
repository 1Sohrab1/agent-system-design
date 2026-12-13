"""Controlled multi-page extraction with JSONL persistence.

This module does not reimplement page extraction. It validates a 1-based page
selection, delegates each page to :func:`study_agent.extraction.page.extract_page`,
and streams the resulting Pydantic records to disk.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

from pydantic import ValidationError

from study_agent.extraction.errors import (
    OutputExistsError,
    OutputFormatError,
    OutputPathError,
    PageNumberOutOfRangeError,
    PdfExtractionError,
)
from study_agent.extraction.models import ExtractedPage, PageExtractionFailure
from study_agent.extraction.page import extract_page, open_pdf

_PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_PROCESSED_DIR = _PROJECT_ROOT / "data" / "processed"

_SLUG_PATTERN = re.compile(r"[^a-z0-9]+")


@dataclass(frozen=True)
class MultiPageExtraction:
    """Summary of one controlled multi-page extraction run.

    ``extracted_pages`` and ``failures`` describe only the pages processed in
    this run. ``skipped_pages`` lists requested pages that were already present
    in an existing output during a resume.
    """

    requested_pages: tuple[int, ...]
    output_path: Path
    failures_path: Path
    extracted_pages: tuple[ExtractedPage, ...]
    failures: tuple[PageExtractionFailure, ...]
    skipped_pages: tuple[int, ...]


def page_range(start: int, end: int) -> tuple[int, ...]:
    """Return an inclusive 1-based page range."""

    _require_int("start", start)
    _require_int("end", end)
    if start < 1:
        raise ValueError(f"start must be at least 1, got {start}")
    if end < 1:
        raise ValueError(f"end must be at least 1, got {end}")
    if end < start:
        raise ValueError(f"end ({end}) must be greater than or equal to start ({start})")
    return tuple(range(start, end + 1))


def validate_page_numbers(page_numbers: Iterable[int]) -> tuple[int, ...]:
    """Validate an explicit 1-based page selection and preserve its order.

    Empty selections, non-integer values, booleans, non-positive values, and
    duplicates are rejected. Nothing is silently converted or deduplicated.
    """

    try:
        values = tuple(page_numbers)
    except TypeError as exc:
        raise TypeError("page_numbers must be an iterable of positive integers") from exc

    if not values:
        raise ValueError("page_numbers must contain at least one page number")

    seen: set[int] = set()
    duplicates: list[int] = []
    for value in values:
        _require_int("page number", value)
        if value < 1:
            raise ValueError(f"page numbers are 1-based, got {value}")
        if value in seen and value not in duplicates:
            duplicates.append(value)
        seen.add(value)

    if duplicates:
        formatted = ", ".join(str(value) for value in duplicates)
        raise ValueError(f"duplicate page numbers are not allowed: {formatted}")

    return values


def default_output_path(
    pdf_path: str | Path,
    *,
    output_dir: Path = DEFAULT_PROCESSED_DIR,
) -> Path:
    """Return the predictable JSONL path for a source PDF."""

    stem = _slugify(Path(pdf_path).stem)
    return output_dir / f"{stem}.pages.jsonl"


def failures_path_for(output_path: Path) -> Path:
    """Return the failures sidecar path for a successful-pages JSONL file."""

    return output_path.with_name(f"{output_path.stem}.failures{output_path.suffix}")


def extract_pages(
    pdf_path: str | Path,
    page_numbers: Iterable[int],
    *,
    output_path: Path | None = None,
    output_dir: Path = DEFAULT_PROCESSED_DIR,
    resume: bool = False,
) -> MultiPageExtraction:
    """Extract a controlled selection of physical PDF pages into JSONL.

    Pages are processed in the order given. A per-page ``PdfExtractionError`` is
    recorded in an append-only failures sidecar and does not stop the remaining
    pages. Successful records are flushed one at a time so an interrupted run
    leaves usable output.

    If ``output_path`` exists and ``resume`` is false, ``OutputExistsError`` is
    raised. With ``resume=True``, page numbers already present in the output are
    skipped and only missing pages are appended.
    """

    path = Path(pdf_path)
    requested = validate_page_numbers(page_numbers)

    document = open_pdf(path)
    try:
        page_count = document.page_count
    finally:
        document.close()  # type: ignore[no-untyped-call]

    for page_number in requested:
        if page_number > page_count:
            raise PageNumberOutOfRangeError(page_number, page_count)

    directory = output_dir.resolve()
    destination = (output_path or default_output_path(path, output_dir=directory)).resolve()
    if not destination.is_relative_to(directory):
        raise OutputPathError(destination, directory)

    if destination.exists() and not resume:
        raise OutputExistsError(destination)

    completed = (
        {page.page_number for page in read_extracted_pages(destination)}
        if destination.exists()
        else set()
    )
    skipped = tuple(number for number in requested if number in completed)
    pending = tuple(number for number in requested if number not in completed)

    directory.mkdir(parents=True, exist_ok=True)
    failure_path = failures_path_for(destination)

    extracted: list[ExtractedPage] = []
    failures: list[PageExtractionFailure] = []

    if pending:
        mode = "a" if destination.exists() else "x"
        with destination.open(mode, encoding="utf-8") as output:
            for page_number in pending:
                try:
                    page = extract_page(path, page_number)
                except PdfExtractionError as exc:
                    failure = PageExtractionFailure(
                        source_filename=path.name,
                        page_number=page_number,
                        error_type=type(exc).__name__,
                        message=str(exc),
                    )
                    failures.append(failure)
                    _append_failure(failure_path, failure)
                else:
                    output.write(page.model_dump_json() + "\n")
                    output.flush()
                    extracted.append(page)

    return MultiPageExtraction(
        requested_pages=requested,
        output_path=destination,
        failures_path=failure_path,
        extracted_pages=tuple(extracted),
        failures=tuple(failures),
        skipped_pages=skipped,
    )


def read_extracted_pages(path: str | Path) -> tuple[ExtractedPage, ...]:
    """Read and validate a successful-pages JSONL file."""

    output_path = Path(path)
    pages: list[ExtractedPage] = []
    seen: set[int] = set()

    with output_path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                page = ExtractedPage.model_validate_json(line)
            except ValidationError as exc:
                raise OutputFormatError(
                    output_path,
                    f"line {line_number} is not a valid extracted page record",
                ) from exc
            if page.page_number in seen:
                raise OutputFormatError(
                    output_path,
                    f"duplicate page number {page.page_number}",
                )
            seen.add(page.page_number)
            pages.append(page)

    return tuple(pages)


def _append_failure(path: Path, failure: PageExtractionFailure) -> None:
    with path.open("a", encoding="utf-8") as handle:
        handle.write(failure.model_dump_json() + "\n")
        handle.flush()


def _require_int(name: str, value: object) -> None:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int, got {type(value).__name__}")


def _slugify(value: str) -> str:
    slug = _SLUG_PATTERN.sub("-", value.lower()).strip("-")
    return slug or "document"
