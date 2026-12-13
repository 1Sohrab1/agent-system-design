"""Deterministic text cleaning and normalization for extracted PDF pages."""

from study_agent.cleaning.errors import (
    CleanedOutputExistsError,
    CleanedOutputPathError,
    CleaningError,
    CleaningInputError,
)
from study_agent.cleaning.furniture import PageFurniture, detect_page_furniture
from study_agent.cleaning.models import (
    AppliedTransformation,
    CleanedPage,
    CleaningStatistics,
    CleaningWarning,
)
from study_agent.cleaning.normalize import (
    collapse_blank_lines,
    find_suspicious_characters,
    normalize_line_endings,
    normalize_persian_characters,
    remove_repeated_footer,
    replace_ligatures,
    strip_page_edges,
    strip_trailing_whitespace,
)
from study_agent.cleaning.pipeline import (
    DEFAULT_PROCESSED_DIR,
    CleaningRun,
    clean_jsonl,
    clean_page,
    clean_pages,
    default_cleaned_output_path,
    read_cleaned_pages,
    summarize,
    write_cleaned_pages,
)

__all__ = [
    "DEFAULT_PROCESSED_DIR",
    "AppliedTransformation",
    "CleanedOutputExistsError",
    "CleanedOutputPathError",
    "CleanedPage",
    "CleaningError",
    "CleaningInputError",
    "CleaningRun",
    "CleaningStatistics",
    "CleaningWarning",
    "PageFurniture",
    "clean_jsonl",
    "clean_page",
    "clean_pages",
    "collapse_blank_lines",
    "default_cleaned_output_path",
    "detect_page_furniture",
    "find_suspicious_characters",
    "normalize_line_endings",
    "normalize_persian_characters",
    "read_cleaned_pages",
    "remove_repeated_footer",
    "replace_ligatures",
    "strip_page_edges",
    "strip_trailing_whitespace",
    "summarize",
    "write_cleaned_pages",
]
