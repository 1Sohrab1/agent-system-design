"""Immutable data contract for structure-aware text chunks.

Chunks are derived from cleaned page text. They keep exact source-page and line
provenance, but they never replace or mutate the cleaned JSONL.
"""

from __future__ import annotations

from enum import StrEnum
from itertools import pairwise

from pydantic import BaseModel, ConfigDict, Field, model_validator

from study_agent.cleaning.models import CleaningWarning
from study_agent.extraction.models import ExtractionWarning


class _FrozenModel(BaseModel):
    """Base model whose instances cannot be mutated after construction."""

    model_config = ConfigDict(frozen=True)


class ChunkContentKind(StrEnum):
    """Conservative description of the content contained in a chunk."""

    PROSE = "prose"
    CODE = "code"
    LAYOUT = "layout"
    MIXED = "mixed"


class ChunkingConfig(_FrozenModel):
    """Character-based limits and overlap policy for one chunking run.

    These are Unicode character limits, not token limits. No tokenizer is
    assumed or configured in this phase.
    """

    target_chars: int = Field(default=1200, ge=1)
    max_chars: int = Field(default=1600, ge=1)
    min_chars: int = Field(default=400, ge=1)
    overlap_chars: int = Field(default=150, ge=0)
    include_running_headers: bool = Field(
        default=False,
        description="Keep detected running page headers in chunk text instead of excluding them.",
    )

    @model_validator(mode="after")
    def _validate_limits(self) -> ChunkingConfig:
        if self.min_chars > self.target_chars:
            raise ValueError("min_chars must be less than or equal to target_chars")
        if self.target_chars > self.max_chars:
            raise ValueError("target_chars must be less than or equal to max_chars")
        if self.overlap_chars >= self.target_chars:
            raise ValueError("overlap_chars must be less than target_chars")
        return self


class ChunkSourcePage(_FrozenModel):
    """The portion of one cleaned source page covered by a chunk."""

    page_number: int = Field(ge=1, description="1-based physical PDF page number.")
    source_raw_sha256: str = Field(
        pattern=r"^[0-9a-f]{64}$",
        description="SHA-256 of the raw extracted text this cleaned page came from.",
    )
    line_start: int = Field(ge=1, description="1-based inclusive first line in cleaned_text.")
    line_end: int = Field(ge=1, description="1-based inclusive last line in cleaned_text.")
    char_start: int = Field(ge=0, description="0-based inclusive character offset.")
    char_end: int = Field(ge=0, description="0-based exclusive character offset.")
    running_header: str | None = Field(
        default=None,
        description="Detected running page header excluded from chunk text, when present.",
    )
    extraction_warnings: tuple[ExtractionWarning, ...]
    cleaning_warnings: tuple[CleaningWarning, ...]

    @model_validator(mode="after")
    def _validate_span(self) -> ChunkSourcePage:
        if self.line_end < self.line_start:
            raise ValueError("line_end must be greater than or equal to line_start")
        if self.char_end <= self.char_start:
            raise ValueError("char_end must be greater than char_start")
        return self


class Chunk(_FrozenModel):
    """One deterministic, structure-aware chunk of cleaned page text."""

    chunk_id: str = Field(
        pattern=r"^[0-9a-f]{64}$",
        description="Deterministic SHA-256 identity derived from source span and text.",
    )
    chunk_index: int = Field(ge=0, description="0-based position in the chunk file.")
    chunking_version: str = Field(min_length=1)
    source_filename: str = Field(min_length=1)
    page_start: int = Field(ge=1, description="First physical source page.")
    page_end: int = Field(ge=1, description="Last physical source page.")
    text: str = Field(min_length=1)
    char_count: int = Field(ge=1)
    content_kind: ChunkContentKind
    heading_path: tuple[str, ...]
    overlap_chars: int = Field(ge=0)
    continued_from_previous: bool = False
    continues_to_next: bool = False
    source_pages: tuple[ChunkSourcePage, ...]
    overlap_source_pages: tuple[ChunkSourcePage, ...] = Field(
        default=(),
        description="Source spans duplicated from the previous chunk for prose overlap.",
    )

    @model_validator(mode="after")
    def _validate_chunk(self) -> Chunk:
        if not self.source_pages:
            raise ValueError("source_pages must contain at least one page")
        if self.page_start > self.page_end:
            raise ValueError("page_start must be less than or equal to page_end")
        if self.page_start != self.source_pages[0].page_number:
            raise ValueError("page_start must match the first source page")
        if self.page_end != self.source_pages[-1].page_number:
            raise ValueError("page_end must match the last source page")
        page_numbers = tuple(page.page_number for page in self.source_pages)
        if any(left >= right for left, right in pairwise(page_numbers)):
            raise ValueError("source_pages must be strictly increasing by page number")
        if any(right != left + 1 for left, right in pairwise(page_numbers)):
            raise ValueError("source_pages must cover consecutive page numbers")
        if self.overlap_source_pages:
            overlap_numbers = tuple(page.page_number for page in self.overlap_source_pages)
            if any(left >= right for left, right in pairwise(overlap_numbers)):
                raise ValueError("overlap_source_pages must be strictly increasing")
            if any(right != left + 1 for left, right in pairwise(overlap_numbers)):
                raise ValueError("overlap_source_pages must cover consecutive page numbers")
        if self.char_count != len(self.text):
            raise ValueError("char_count must equal len(text)")
        if self.overlap_chars > self.char_count:
            raise ValueError("overlap_chars must not exceed char_count")
        return self


class ChunkingWarning(_FrozenModel):
    """A non-fatal issue found while preparing or chunking pages."""

    code: str = Field(min_length=1)
    message: str = Field(min_length=1)
    page_number: int | None = Field(default=None, ge=1)


class ChunkingStatistics(_FrozenModel):
    """Aggregate statistics for one chunking run."""

    page_count: int = Field(ge=0)
    chunk_count: int = Field(ge=0)
    total_chars: int = Field(ge=0)
    min_chunk_chars: int = Field(ge=0)
    max_chunk_chars: int = Field(ge=0)
    mean_chunk_chars: float = Field(ge=0.0)
    chunks_spanning_pages: int = Field(ge=0)
    warning_count: int = Field(ge=0)
