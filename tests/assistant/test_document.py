"""Source PDF validation tests."""

from pathlib import Path

import pytest

from assistant.document import validate_pdf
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
