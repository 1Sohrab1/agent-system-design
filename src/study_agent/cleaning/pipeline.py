"""Cleaning pipeline, JSONL persistence, and public orchestration."""

from __future__ import annotations

import hashlib
import os
import re
import tempfile
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TextIO

from pydantic import ValidationError

from study_agent.cleaning.errors import (
    CleanedOutputExistsError,
    CleanedOutputPathError,
    CleaningInputError,
)
from study_agent.cleaning.furniture import (
    PageFurniture,
    detect_page_furniture,
    footer_template,
    header_template,
)
from study_agent.cleaning.models import (
    AppliedTransformation,
    CleanedPage,
    CleaningStatistics,
    CleaningWarning,
)
from study_agent.cleaning.normalize import (
    collapse_blank_lines,
    find_suspicious_characters,
    first_nonempty_line,
    last_nonempty_line,
    normalize_line_endings,
    normalize_persian_characters,
    remove_repeated_footer,
    replace_ligatures,
    strip_page_edges,
    strip_trailing_whitespace,
)
from study_agent.extraction.errors import PdfExtractionError
from study_agent.extraction.models import ExtractedPage
from study_agent.extraction.multipage import read_extracted_pages

_PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_PROCESSED_DIR = _PROJECT_ROOT / "data" / "processed"
_SLUG_PATTERN = re.compile(r"[^a-z0-9]+")


@dataclass(frozen=True)
class CleaningRun:
    """Summary of one cleaned-JSONL run."""

    input_path: Path
    output_path: Path
    pages: tuple[CleanedPage, ...]
    statistics: CleaningStatistics


def clean_page(page: ExtractedPage, *, furniture: PageFurniture | None = None) -> CleanedPage:
    """Clean one extracted page deterministically.

    Without a batch-level ``PageFurniture``, no repeated footer is removed and
    no furniture warning is produced.
    """

    decisions = furniture if furniture is not None else PageFurniture()
    transformations: dict[str, int] = {}
    warnings: list[CleaningWarning] = []

    text, removed_footers = remove_repeated_footer(page.raw_text, decisions.removable_footers)
    _record(transformations, "remove_repeated_footer", removed_footers)

    text, count = normalize_line_endings(text)
    _record(transformations, "normalize_line_endings", count)

    text, count = strip_trailing_whitespace(text)
    _record(transformations, "strip_trailing_whitespace", count)

    text, count = collapse_blank_lines(text)
    _record(transformations, "collapse_blank_lines", count)

    text, count = strip_page_edges(text)
    _record(transformations, "strip_page_edges", count)

    text, count = replace_ligatures(text)
    _record(transformations, "replace_ligatures", count)

    text, count = normalize_persian_characters(text)
    _record(transformations, "normalize_persian_characters", count)

    warnings.extend(
        _furniture_warnings(
            page.raw_text,
            decisions,
            footer_removed=removed_footers > 0,
        )
    )
    warnings.extend(find_suspicious_characters(text))

    return CleanedPage(
        source_filename=page.source_filename,
        page_number=page.page_number,
        source_raw_sha256=hashlib.sha256(page.raw_text.encode("utf-8")).hexdigest(),
        cleaned_text=text,
        extraction_warnings=page.warnings,
        cleaning_warnings=tuple(warnings),
        transformations=_transformations(transformations),
    )


def clean_pages(pages: Iterable[ExtractedPage]) -> tuple[CleanedPage, ...]:
    """Clean a batch of extracted pages, preserving their order."""

    page_list = tuple(pages)
    if not page_list:
        raise ValueError("pages must contain at least one page")

    furniture = detect_page_furniture(page_list)
    return tuple(clean_page(page, furniture=furniture) for page in page_list)


def summarize(cleaned: Sequence[CleanedPage]) -> CleaningStatistics:
    """Aggregate warnings and transformations for a cleaning run."""

    counts: dict[str, int] = {}
    for page in cleaned:
        for transformation in page.transformations:
            counts[transformation.name] = (
                counts.get(transformation.name, 0) + transformation.occurrences
            )

    return CleaningStatistics(
        page_count=len(cleaned),
        warning_count=sum(len(page.cleaning_warnings) for page in cleaned),
        pages_with_warnings=sum(1 for page in cleaned if page.cleaning_warnings),
        transformations=_transformations(counts),
    )


def default_cleaned_output_path(
    pages: Sequence[ExtractedPage],
    *,
    output_dir: Path = DEFAULT_PROCESSED_DIR,
) -> Path:
    """Return the predictable cleaned JSONL path for one source PDF."""

    if not pages:
        raise ValueError("pages must contain at least one page")

    source_names = {page.source_filename for page in pages}
    if len(source_names) != 1:
        raise ValueError("pages must share a single source_filename")

    stem = _slugify(Path(next(iter(source_names))).stem)
    return output_dir / f"{stem}.cleaned.jsonl"


def write_cleaned_pages(
    pages: Iterable[CleanedPage],
    output_path: str | Path,
    *,
    output_dir: Path = DEFAULT_PROCESSED_DIR,
) -> Path:
    """Write cleaned records to a new JSONL file without overwriting."""

    page_list = tuple(pages)
    if not page_list:
        raise ValueError("pages must contain at least one cleaned page")

    directory = output_dir.resolve()
    destination = Path(output_path).resolve()
    if not destination.is_relative_to(directory):
        raise CleanedOutputPathError(destination, directory)
    if destination.exists():
        raise CleanedOutputExistsError(destination)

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
            _write_cleaned_jsonl(handle, page_list)
            handle.flush()
            os.fsync(handle.fileno())

        try:
            # ``os.link`` publishes atomically and fails if another process
            # created the destination after the pre-check above.
            os.link(temp_path, destination)
        except FileExistsError as exc:
            raise CleanedOutputExistsError(destination) from exc
        return destination
    finally:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)


def clean_jsonl(
    input_path: str | Path,
    *,
    output_path: Path | None = None,
    output_dir: Path = DEFAULT_PROCESSED_DIR,
) -> CleaningRun:
    """Clean an existing raw extraction JSONL and write a separate result.

    The input file is read only. An existing cleaned output is never
    overwritten.
    """

    source_path = Path(input_path)
    try:
        raw_pages = read_extracted_pages(source_path)
    except (PdfExtractionError, OSError, UnicodeError) as exc:
        raise CleaningInputError(source_path, str(exc)) from exc

    if not raw_pages:
        raise CleaningInputError(source_path, "input contains no page records")

    cleaned = clean_pages(raw_pages)
    if output_path is None:
        try:
            destination = default_cleaned_output_path(raw_pages, output_dir=output_dir)
        except ValueError as exc:
            raise CleaningInputError(source_path, str(exc)) from exc
    else:
        destination = output_path

    written = write_cleaned_pages(cleaned, destination, output_dir=output_dir)
    return CleaningRun(
        input_path=source_path,
        output_path=written,
        pages=cleaned,
        statistics=summarize(cleaned),
    )


def read_cleaned_pages(path: str | Path) -> tuple[CleanedPage, ...]:
    """Read and validate a cleaned-record JSONL file."""

    output_path = Path(path)
    pages: list[CleanedPage] = []
    seen: set[int] = set()

    try:
        with output_path.open("r", encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, start=1):
                if not line.strip():
                    continue
                try:
                    page = CleanedPage.model_validate_json(line)
                except ValidationError as exc:
                    raise CleaningInputError(
                        output_path,
                        f"line {line_number} is not a valid cleaned page record",
                    ) from exc
                if page.page_number in seen:
                    raise CleaningInputError(
                        output_path,
                        f"duplicate page number {page.page_number}",
                    )
                seen.add(page.page_number)
                pages.append(page)
    except (OSError, UnicodeError) as exc:
        raise CleaningInputError(output_path, str(exc)) from exc

    if not pages:
        raise CleaningInputError(output_path, "input contains no cleaned page records")

    return tuple(pages)


def _write_cleaned_jsonl(handle: TextIO, pages: Sequence[CleanedPage]) -> None:
    for page in pages:
        handle.write(page.model_dump_json() + "\n")


def _furniture_warnings(
    raw_text: str,
    furniture: PageFurniture,
    *,
    footer_removed: bool,
) -> list[CleaningWarning]:
    warnings: list[CleaningWarning] = []

    header = first_nonempty_line(raw_text)
    if header is not None and header_template(header) in furniture.preserved_header_templates:
        warnings.append(
            CleaningWarning(
                code="repeated_header_preserved",
                message=(
                    f"Preserved repeated header candidate {header!r}; "
                    "it may contain a chapter title or page number."
                ),
            )
        )

    footer = last_nonempty_line(raw_text)
    if (
        not footer_removed
        and footer is not None
        and footer_template(footer) in furniture.preserved_footer_templates
    ):
        warnings.append(
            CleaningWarning(
                code="repeated_footer_preserved",
                message=(
                    f"Preserved repeated footer candidate {footer!r}; "
                    "automatic removal was not considered safe."
                ),
            )
        )

    return warnings


def _record(counts: dict[str, int], name: str, count: int) -> None:
    if count > 0:
        counts[name] = counts.get(name, 0) + count


def _transformations(counts: dict[str, int]) -> tuple[AppliedTransformation, ...]:
    return tuple(
        AppliedTransformation(name=name, occurrences=count)
        for name, count in sorted(counts.items())
    )


def _slugify(value: str) -> str:
    slug = _SLUG_PATTERN.sub("-", value.lower()).strip("-")
    return slug or "document"
