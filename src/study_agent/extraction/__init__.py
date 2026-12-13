"""PDF page extraction based on PyMuPDF."""

from study_agent.extraction.errors import (
    PageNumberOutOfRangeError,
    PdfExtractionError,
    PdfNotFoundError,
    PdfUnreadableError,
)
from study_agent.extraction.models import (
    BoundingBox,
    ExtractedPage,
    ExtractionWarning,
    RasterImageMetadata,
    TextBlock,
    VectorDrawingMetadata,
)
from study_agent.extraction.page import extract_page, open_pdf

__all__ = [
    "BoundingBox",
    "ExtractedPage",
    "ExtractionWarning",
    "PageNumberOutOfRangeError",
    "PdfExtractionError",
    "PdfNotFoundError",
    "PdfUnreadableError",
    "RasterImageMetadata",
    "TextBlock",
    "VectorDrawingMetadata",
    "extract_page",
    "open_pdf",
]
