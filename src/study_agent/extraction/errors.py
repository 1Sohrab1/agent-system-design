"""Public exceptions raised by the PDF extraction API."""

from __future__ import annotations

from pathlib import Path


class PdfExtractionError(Exception):
    """Base class for all PDF extraction failures."""


class PdfNotFoundError(PdfExtractionError):
    """Raised when the requested PDF path does not exist."""

    def __init__(self, path: Path) -> None:
        self.path = path
        super().__init__(f"PDF file not found: {path}")


class PdfUnreadableError(PdfExtractionError):
    """Raised when a file exists but cannot be used as a PDF."""

    def __init__(self, path: Path, reason: str) -> None:
        self.path = path
        self.reason = reason
        super().__init__(f"Cannot read PDF '{path}': {reason}")


class PageNumberOutOfRangeError(PdfExtractionError):
    """Raised when a 1-based page number does not exist in the PDF."""

    def __init__(self, page_number: int, page_count: int) -> None:
        self.page_number = page_number
        self.page_count = page_count
        super().__init__(
            f"Page number {page_number} is out of range; the PDF has {page_count} page(s)."
        )


class OutputExistsError(PdfExtractionError):
    """Raised when a result file already exists and resume was not requested."""

    def __init__(self, path: Path) -> None:
        self.path = path
        super().__init__(
            f"Output file already exists: {path}. Pass resume=True to append missing pages."
        )


class OutputPathError(PdfExtractionError):
    """Raised when an output path escapes the allowed output directory."""

    def __init__(self, path: Path, output_dir: Path) -> None:
        self.path = path
        self.output_dir = output_dir
        super().__init__(f"Output path '{path}' must be inside '{output_dir}'.")


class OutputFormatError(PdfExtractionError):
    """Raised when an existing result file cannot be used for resumption."""

    def __init__(self, path: Path, detail: str) -> None:
        self.path = path
        self.detail = detail
        super().__init__(f"Cannot use existing output '{path}': {detail}.")
