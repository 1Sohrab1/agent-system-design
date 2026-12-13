"""Immutable data contract for one extracted PDF page.

The models store only what the extractor observed. They do not normalize text,
repair corrupted glyphs, infer printed page numbers, or interpret the meaning
of vector drawings.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

from pydantic import BaseModel, ConfigDict, Field, model_validator


class _FrozenModel(BaseModel):
    """Base model whose instances cannot be mutated after construction."""

    model_config = ConfigDict(frozen=True)


class BoundingBox(_FrozenModel):
    """Rectangle in PDF points with a top-left origin."""

    x0: float
    y0: float
    x1: float
    y1: float

    @model_validator(mode="after")
    def _validate_geometry(self) -> BoundingBox:
        coordinates = (self.x0, self.y0, self.x1, self.y1)
        if not all(math.isfinite(value) for value in coordinates):
            raise ValueError("bounding box coordinates must be finite")
        if self.x0 > self.x1 or self.y0 > self.y1:
            raise ValueError("bounding box must satisfy x0 <= x1 and y0 <= y1")
        return self

    @classmethod
    def from_sequence(cls, values: Sequence[float]) -> BoundingBox:
        """Build a box from PyMuPDF's ``(x0, y0, x1, y1)`` representation."""

        x0, y0, x1, y1 = values
        return cls(x0=float(x0), y0=float(y0), x1=float(x1), y1=float(y1))


class TextBlock(_FrozenModel):
    """A single text block reported by PyMuPDF's block extraction."""

    text: str = Field(description="Block text exactly as returned by the extractor.")
    bounding_box: BoundingBox
    block_number: int = Field(ge=0, description="PyMuPDF block index within the page.")
    line_count: int = Field(ge=1, description="Number of text lines in the block.")


class RasterImageMetadata(_FrozenModel):
    """Placement and identity metadata for one raster image on a page."""

    bounding_box: BoundingBox
    xref: int = Field(ge=0, description="PDF cross-reference number of the image object.")
    width: int | None = Field(default=None, ge=0)
    height: int | None = Field(default=None, ge=0)


class VectorDrawingMetadata(_FrozenModel):
    """Metadata for one vector drawing path.

    ``drawing_type`` and ``path_item_count`` describe the raw path only. They do
    not imply that the drawing has been semantically understood.
    """

    bounding_box: BoundingBox
    drawing_type: str | None = Field(
        default=None,
        description="Mapped PyMuPDF path type, such as 'stroke', 'fill', or 'fill+stroke'.",
    )
    path_item_count: int = Field(
        ge=0,
        description="Number of path construction items in the raw drawing.",
    )


class ExtractionWarning(_FrozenModel):
    """A non-fatal problem encountered while extracting one page."""

    code: str = Field(min_length=1, description="Stable machine-readable warning code.")
    message: str = Field(description="Human-readable warning detail.")


class ExtractedPage(_FrozenModel):
    """Raw extraction result for one physical PDF page."""

    source_filename: str = Field(min_length=1, description="Name of the source PDF file.")
    page_number: int = Field(ge=1, description="1-based physical PDF page number.")
    raw_text: str = Field(description="Page text exactly as returned by the extractor.")
    text_blocks: tuple[TextBlock, ...]
    raster_images: tuple[RasterImageMetadata, ...]
    vector_drawings: tuple[VectorDrawingMetadata, ...]
    warnings: tuple[ExtractionWarning, ...]


class PageExtractionFailure(_FrozenModel):
    """A page that could not be extracted during a multi-page run."""

    source_filename: str = Field(min_length=1, description="Name of the source PDF file.")
    page_number: int = Field(ge=1, description="1-based physical PDF page number.")
    error_type: str = Field(min_length=1, description="Exception class name.")
    message: str = Field(min_length=1, description="Human-readable failure detail.")
