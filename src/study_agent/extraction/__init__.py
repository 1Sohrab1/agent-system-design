"""PDF page extraction based on PyMuPDF."""

from study_agent.extraction.errors import (
    OutputExistsError,
    OutputFormatError,
    OutputPathError,
    PageNumberOutOfRangeError,
    PdfExtractionError,
    PdfNotFoundError,
    PdfUnreadableError,
)
from study_agent.extraction.models import (
    BoundingBox,
    ExtractedPage,
    ExtractionWarning,
    PageExtractionFailure,
    RasterImageMetadata,
    TextBlock,
    VectorDrawingMetadata,
)
from study_agent.extraction.multipage import (
    DEFAULT_PROCESSED_DIR,
    MultiPageExtraction,
    default_output_path,
    extract_pages,
    failures_path_for,
    page_range,
    read_extracted_pages,
    validate_page_numbers,
)
from study_agent.extraction.page import extract_page, open_pdf

__all__ = [
    "DEFAULT_PROCESSED_DIR",
    "BoundingBox",
    "ExtractedPage",
    "ExtractionWarning",
    "MultiPageExtraction",
    "OutputExistsError",
    "OutputFormatError",
    "OutputPathError",
    "PageExtractionFailure",
    "PageNumberOutOfRangeError",
    "PdfExtractionError",
    "PdfNotFoundError",
    "PdfUnreadableError",
    "RasterImageMetadata",
    "TextBlock",
    "VectorDrawingMetadata",
    "default_output_path",
    "extract_page",
    "extract_pages",
    "failures_path_for",
    "open_pdf",
    "page_range",
    "read_extracted_pages",
    "validate_page_numbers",
]
