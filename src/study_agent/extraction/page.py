"""Page-level orchestration for PDF extraction."""

from __future__ import annotations

from pathlib import Path

import pymupdf

from study_agent.extraction.errors import (
    PageNumberOutOfRangeError,
    PdfNotFoundError,
    PdfUnreadableError,
)
from study_agent.extraction.images import inspect_raster_images
from study_agent.extraction.models import ExtractedPage, ExtractionWarning
from study_agent.extraction.text import extract_raw_text, extract_text_blocks
from study_agent.extraction.vectors import inspect_vector_drawings


def open_pdf(path: str | Path) -> pymupdf.Document:
    """Open a PDF for reading.

    The caller owns the returned document and must close it. Missing files,
    non-PDF files, and password-protected files are reported as extraction
    errors instead of leaking library-specific exceptions.
    """

    pdf_path = Path(path)
    if not pdf_path.is_file():
        raise PdfNotFoundError(pdf_path)

    try:
        # PyMuPDF 2.2 ships py.typed but leaves open/close unannotated.
        document = pymupdf.open(str(pdf_path))  # type: ignore[no-untyped-call]
    except Exception as exc:
        raise PdfUnreadableError(pdf_path, _error_reason(exc)) from exc

    try:
        if not document.is_pdf:
            raise PdfUnreadableError(pdf_path, "file is not a PDF document")
        if document.needs_pass:
            raise PdfUnreadableError(pdf_path, "document is password-protected")
    except Exception:
        document.close()  # type: ignore[no-untyped-call]
        raise

    return document


def extract_page(pdf_path: str | Path, page_number: int) -> ExtractedPage:
    """Extract one physical PDF page using a 1-based page number.

    ``page_number`` must be an ``int``. ``bool`` is rejected explicitly because
    it is an ``int`` subclass.

    Extraction stages fail independently: if one stage cannot read the page, an
    ``ExtractionWarning`` is recorded and that stage returns an empty result.
    Callers should inspect ``warnings`` before treating missing content as real.
    """

    if isinstance(page_number, bool) or not isinstance(page_number, int):
        raise TypeError(f"page_number must be an int, got {type(page_number).__name__}")

    path = Path(pdf_path)
    document = open_pdf(path)
    try:
        if page_number < 1 or page_number > document.page_count:
            raise PageNumberOutOfRangeError(page_number, document.page_count)
        try:
            page = document[page_number - 1]
        except (
            pymupdf.mupdf.FzErrorBase,
            RuntimeError,
            ValueError,
            IndexError,
        ) as exc:
            raise PdfUnreadableError(path, _error_reason(exc)) from exc

        warnings: list[ExtractionWarning] = []

        try:
            raw_text = extract_raw_text(page)
        except Exception as exc:
            warnings.append(_warning("text_extraction_failed", exc))
            raw_text = ""

        try:
            text_blocks = extract_text_blocks(page)
        except Exception as exc:
            warnings.append(_warning("text_blocks_failed", exc))
            text_blocks = ()

        try:
            raster_images = inspect_raster_images(page)
        except Exception as exc:
            warnings.append(_warning("raster_images_failed", exc))
            raster_images = ()

        try:
            vector_drawings = inspect_vector_drawings(page)
        except Exception as exc:
            warnings.append(_warning("vector_drawings_failed", exc))
            vector_drawings = ()

        return ExtractedPage(
            source_filename=path.name,
            page_number=page_number,
            raw_text=raw_text,
            text_blocks=text_blocks,
            raster_images=raster_images,
            vector_drawings=vector_drawings,
            warnings=tuple(warnings),
        )
    finally:
        document.close()  # type: ignore[no-untyped-call]


def _warning(code: str, exc: Exception) -> ExtractionWarning:
    return ExtractionWarning(
        code=code,
        message=f"{type(exc).__name__}: {exc}",
    )


def _error_reason(exc: Exception) -> str:
    message = str(exc).strip()
    return message or type(exc).__name__
