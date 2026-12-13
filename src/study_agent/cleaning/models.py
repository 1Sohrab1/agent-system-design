"""Immutable data contract for cleaned PDF page text.

Cleaned records reference the raw extraction rather than replacing it. The raw
text is fingerprinted with SHA-256, and no cleaned record claims that suspicious
PDF characters were repaired.
"""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field

from study_agent.extraction.models import ExtractionWarning


class _FrozenModel(BaseModel):
    """Base model whose instances cannot be mutated after construction."""

    model_config = ConfigDict(frozen=True)


class CleaningWarning(_FrozenModel):
    """A non-fatal issue found while cleaning one page."""

    code: str = Field(min_length=1, description="Stable machine-readable warning code.")
    message: str = Field(min_length=1, description="Human-readable warning detail.")
    line_number: int | None = Field(
        default=None,
        ge=1,
        description="1-based line number in the cleaned text, when relevant.",
    )


class AppliedTransformation(_FrozenModel):
    """One deterministic transformation and how often it applied."""

    name: str = Field(min_length=1, description="Stable transformation name.")
    occurrences: int = Field(ge=1, description="Number of changes made by the transformation.")


class CleanedPage(_FrozenModel):
    """Cleaned text for one physical PDF page."""

    source_filename: str = Field(min_length=1, description="Name of the source PDF file.")
    page_number: int = Field(ge=1, description="1-based physical PDF page number.")
    source_raw_sha256: str = Field(
        pattern=r"^[0-9a-f]{64}$",
        description="SHA-256 of the raw extracted text this record was cleaned from.",
    )
    cleaned_text: str = Field(
        description="Text after the documented deterministic transformations."
    )
    extraction_warnings: tuple[ExtractionWarning, ...]
    cleaning_warnings: tuple[CleaningWarning, ...]
    transformations: tuple[AppliedTransformation, ...]


class CleaningStatistics(_FrozenModel):
    """Aggregate statistics for one cleaning run."""

    page_count: int = Field(ge=0)
    warning_count: int = Field(ge=0)
    pages_with_warnings: int = Field(ge=0)
    transformations: tuple[AppliedTransformation, ...]
