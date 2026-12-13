from __future__ import annotations

from pathlib import Path

import pymupdf
import pytest

from study_agent.extraction import (
    PageNumberOutOfRangeError,
    PdfExtractionError,
    PdfNotFoundError,
    PdfUnreadableError,
    extract_page,
    open_pdf,
)


class _DamagedPageDocument:
    page_count = 2

    def __init__(self) -> None:
        self.closed = False

    def __getitem__(self, index: int) -> object:
        raise RuntimeError("page tree is damaged")

    def close(self) -> None:
        self.closed = True


class _ProgrammingErrorDocument:
    page_count = 2

    def __init__(self) -> None:
        self.closed = False

    def __getitem__(self, index: int) -> object:
        raise AssertionError("programming error")

    def close(self) -> None:
        self.closed = True


def test_open_pdf_returns_a_document(two_page_pdf: Path) -> None:
    document = open_pdf(two_page_pdf)
    try:
        assert document.page_count == 2
        assert document.is_pdf is True
    finally:
        document.close()  # type: ignore[no-untyped-call]


def test_page_loading_failure_is_translated_to_domain_error(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    damaged = _DamagedPageDocument()

    def fake_open_pdf(_path: str | Path) -> _DamagedPageDocument:
        return damaged

    monkeypatch.setattr("study_agent.extraction.page.open_pdf", fake_open_pdf)

    with pytest.raises(PdfUnreadableError) as exc_info:
        extract_page(tmp_path / "damaged.pdf", 1)

    assert isinstance(exc_info.value, PdfExtractionError)
    assert exc_info.value.reason == "page tree is damaged"
    assert isinstance(exc_info.value.__cause__, RuntimeError)
    assert damaged.closed is True


def test_page_lookup_programming_errors_are_not_misreported(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    document = _ProgrammingErrorDocument()

    def fake_open_pdf(_path: str | Path) -> _ProgrammingErrorDocument:
        return document

    monkeypatch.setattr("study_agent.extraction.page.open_pdf", fake_open_pdf)

    with pytest.raises(AssertionError, match="programming error"):
        extract_page(tmp_path / "valid.pdf", 1)

    assert document.closed is True


@pytest.mark.parametrize("page_number", [0, -1, 3])
def test_invalid_page_numbers_are_rejected(
    two_page_pdf: Path,
    page_number: int,
) -> None:
    with pytest.raises(PageNumberOutOfRangeError) as exc_info:
        extract_page(two_page_pdf, page_number)

    assert exc_info.value.page_number == page_number
    assert exc_info.value.page_count == 2
    assert "out of range" in str(exc_info.value)


@pytest.mark.parametrize(
    ("page_number", "type_name"),
    [
        pytest.param(True, "bool", id="bool"),
        pytest.param(1.0, "float", id="float"),
        pytest.param("1", "str", id="str"),
    ],
)
def test_non_integer_page_numbers_are_rejected(
    tmp_path: Path,
    page_number: object,
    type_name: str,
) -> None:
    # The path does not exist: a TypeError proves the page number is validated
    # before the extractor attempts to open the PDF.
    with pytest.raises(TypeError) as exc_info:
        extract_page(tmp_path / "does-not-exist.pdf", page_number)  # type: ignore[arg-type]

    message = str(exc_info.value)
    assert "page_number must be an int" in message
    assert type_name in message


def test_missing_file_is_reported(tmp_path: Path) -> None:
    missing = tmp_path / "does-not-exist.pdf"

    with pytest.raises(PdfNotFoundError) as exc_info:
        extract_page(missing, 1)

    assert exc_info.value.path == missing


def test_unreadable_file_is_reported(broken_pdf: Path) -> None:
    with pytest.raises(PdfUnreadableError) as exc_info:
        extract_page(broken_pdf, 1)

    assert exc_info.value.path == broken_pdf
    assert exc_info.value.reason


def test_non_pdf_file_is_reported(png_file: Path) -> None:
    with pytest.raises(PdfUnreadableError) as exc_info:
        extract_page(png_file, 1)

    assert "not a PDF" in exc_info.value.reason


def test_password_protected_file_is_reported(tmp_path: Path) -> None:
    protected = tmp_path / "protected.pdf"
    document = pymupdf.open()
    try:
        page = document.new_page()
        page.insert_text((50, 50), "secret")
        document.save(
            str(protected),
            encryption=pymupdf.PDF_ENCRYPT_AES_256,
            owner_pw="owner-password",
            user_pw="user-password",
        )
    finally:
        document.close()  # type: ignore[no-untyped-call]

    with pytest.raises(PdfUnreadableError) as exc_info:
        extract_page(protected, 1)

    assert "password" in exc_info.value.reason.lower()
