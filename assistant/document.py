"""Validation and text extraction of the fixed source PDF."""

from dataclasses import dataclass
from pathlib import Path

from pypdf import PdfReader

from assistant.errors import PdfValidationError

_PDF_MAGIC = b"%PDF-"


@dataclass(frozen=True, slots=True)
class UploadedDocument:
    """Extracted text of the PDF, used as model context."""

    text: str


def validate_pdf(path: Path) -> None:
    """Ensure the document exists and looks like a PDF; raise PdfValidationError otherwise."""
    if not path.exists():
        raise PdfValidationError(f"فایل سند یافت نشد: {path}")
    if not path.is_file():
        raise PdfValidationError(f"مسیر سند یک فایل نیست: {path}")
    try:
        if path.stat().st_size == 0:
            raise PdfValidationError(f"فایل سند خالی است: {path}")
        with path.open("rb") as handle:
            header = handle.read(len(_PDF_MAGIC))
    except OSError as error:
        raise PdfValidationError(f"خواندن فایل سند ممکن نشد: {path}") from error
    if header != _PDF_MAGIC:
        raise PdfValidationError(f"فایل سند یک PDF معتبر نیست: {path}")


def extract_document_text(path: Path) -> UploadedDocument:
    """Validate and extract all readable text from the PDF."""
    validate_pdf(path)
    try:
        reader = PdfReader(path)
        pages = [page.extract_text() or "" for page in reader.pages]
        text = "\n".join(page.strip() for page in pages if page.strip())
    except Exception as error:  # pypdf raises several parser exceptions.
        raise PdfValidationError("استخراج متن از سند ناموفق بود.") from error
    if not text.strip():
        raise PdfValidationError("سند متن قابل‌خواندنی ندارد.")
    return UploadedDocument(text=text)
