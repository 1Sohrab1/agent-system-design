"""Source PDF validation tests."""

from pathlib import Path

import pytest
from pypdf import PdfWriter

from assistant.document import extract_document_text, validate_pdf
from assistant.errors import PdfValidationError


def test_missing_file_is_rejected(tmp_path: Path) -> None:
    with pytest.raises(PdfValidationError):
        validate_pdf(tmp_path / "missing.pdf")


def test_directory_path_is_rejected(tmp_path: Path) -> None:
    with pytest.raises(PdfValidationError):
        validate_pdf(tmp_path)


def test_non_pdf_content_is_rejected(tmp_path: Path) -> None:
    path = tmp_path / "fake.pdf"
    path.write_text("not a pdf", encoding="utf-8")

    with pytest.raises(PdfValidationError):
        validate_pdf(path)


def test_empty_file_is_rejected(tmp_path: Path) -> None:
    path = tmp_path / "empty.pdf"
    path.touch()

    with pytest.raises(PdfValidationError):
        validate_pdf(path)


def test_valid_pdf_header_is_accepted(tmp_path: Path) -> None:
    path = tmp_path / "ok.pdf"
    path.write_bytes(b"%PDF-1.7\n%binary\n")

    validate_pdf(path)


def test_extract_document_text_rejects_pdf_without_text(tmp_path: Path) -> None:
    pdf_path = tmp_path / "blank.pdf"
    writer = PdfWriter()
    writer.add_blank_page(width=200, height=200)
    with pdf_path.open("wb") as handle:
        writer.write(handle)

    with pytest.raises(PdfValidationError):
        extract_document_text(pdf_path)
