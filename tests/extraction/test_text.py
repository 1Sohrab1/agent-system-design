from __future__ import annotations

from pathlib import Path

import pytest

from study_agent.extraction.models import ExtractedPage
from study_agent.extraction.page import extract_page
from study_agent.extraction.text import extract_raw_text


class _FakePage:
    """Minimal page stub for extractor-level tests."""

    def __init__(self, text: str) -> None:
        self._text = text

    def get_text(self, mode: str, *, sort: bool) -> str:
        assert mode == "text"
        assert sort is True
        return self._text


def test_page_numbers_are_one_based(two_page_pdf: Path) -> None:
    first = extract_page(two_page_pdf, 1)
    second = extract_page(two_page_pdf, 2)

    assert first.page_number == 1
    assert second.page_number == 2
    assert "First page content" in first.raw_text
    assert "Second page content" in second.raw_text
    assert "Second page content" not in first.raw_text


def test_raw_text_and_source_filename_are_reported(text_pdf: Path) -> None:
    page = extract_page(text_pdf, 1)

    assert page.source_filename == "text.pdf"
    assert page.raw_text == "Hello page one\n\nsecond block"
    assert page.warnings == ()


def test_extract_raw_text_preserves_leading_and_trailing_whitespace() -> None:
    padded = "\n  padded text  \n"

    assert extract_raw_text(_FakePage(padded)) == padded  # type: ignore[arg-type]


def test_page_orchestration_preserves_raw_text_verbatim(
    monkeypatch: pytest.MonkeyPatch,
    text_pdf: Path,
) -> None:
    padded = "\n  padded text  \n"

    def fake_extract_raw_text(_page: object) -> str:
        return padded

    monkeypatch.setattr(
        "study_agent.extraction.page.extract_raw_text",
        fake_extract_raw_text,
    )

    page = extract_page(text_pdf, 1)

    assert page.raw_text == padded


def test_page_orchestration_preserves_unusual_extractor_output(
    monkeypatch: pytest.MonkeyPatch,
    text_pdf: Path,
) -> None:
    # This test exercises page orchestration only. It does not prove that
    # PyMuPDF decodes these characters from a real PDF.
    unusual = "control:\x02 equals:\u00bc ligature:\ufb01"

    def fake_extract_raw_text(_page: object) -> str:
        return unusual

    monkeypatch.setattr(
        "study_agent.extraction.page.extract_raw_text",
        fake_extract_raw_text,
    )

    page = extract_page(text_pdf, 1)

    assert page.raw_text == unusual


def test_empty_page_returns_empty_text_and_no_blocks(empty_pdf: Path) -> None:
    page = extract_page(empty_pdf, 1)

    assert page.raw_text == ""
    assert page.text_blocks == ()
    assert page.raster_images == ()
    assert page.vector_drawings == ()
    assert page.warnings == ()


def test_text_light_page_is_still_extracted(text_light_pdf: Path) -> None:
    page = extract_page(text_light_pdf, 1)

    assert page.raw_text.strip() == "A"
    assert len(page.text_blocks) == 1
    assert page.text_blocks[0].text.strip() == "A"


def test_text_blocks_expose_boxes_and_layout_metadata(text_pdf: Path) -> None:
    page = extract_page(text_pdf, 1)

    assert len(page.text_blocks) == 2
    for block in page.text_blocks:
        assert block.block_number >= 0
        assert block.line_count >= 1
        assert block.bounding_box.x0 < block.bounding_box.x1
        assert block.bounding_box.y0 < block.bounding_box.y1
        assert 0 <= block.bounding_box.x0 < 300
        assert 0 <= block.bounding_box.y0 < 400


def _extract_with_failing_stage(
    monkeypatch: pytest.MonkeyPatch,
    pdf_path: Path,
    target_name: str,
    message: str,
) -> ExtractedPage:
    def fail(_page: object) -> object:
        raise RuntimeError(message)

    monkeypatch.setattr(f"study_agent.extraction.page.{target_name}", fail)
    return extract_page(pdf_path, 1)


def _assert_warning(page: ExtractedPage, code: str, message: str) -> None:
    assert len(page.warnings) == 1
    assert page.warnings[0].code == code
    assert message in page.warnings[0].message


def test_text_extraction_failure_warns_and_keeps_blocks(
    monkeypatch: pytest.MonkeyPatch,
    text_pdf: Path,
) -> None:
    page = _extract_with_failing_stage(
        monkeypatch,
        text_pdf,
        "extract_raw_text",
        "synthetic text failure",
    )

    assert page.raw_text == ""
    assert len(page.text_blocks) == 2
    _assert_warning(page, "text_extraction_failed", "synthetic text failure")


def test_text_block_extraction_failure_warns_and_keeps_raw_text(
    monkeypatch: pytest.MonkeyPatch,
    text_pdf: Path,
) -> None:
    page = _extract_with_failing_stage(
        monkeypatch,
        text_pdf,
        "extract_text_blocks",
        "synthetic block failure",
    )

    assert page.text_blocks == ()
    assert "Hello page one" in page.raw_text
    _assert_warning(page, "text_blocks_failed", "synthetic block failure")


def test_raster_extraction_failure_warns_and_keeps_vector_drawings(
    monkeypatch: pytest.MonkeyPatch,
    asset_pdf: Path,
) -> None:
    page = _extract_with_failing_stage(
        monkeypatch,
        asset_pdf,
        "inspect_raster_images",
        "synthetic raster failure",
    )

    assert page.raster_images == ()
    assert len(page.vector_drawings) == 2
    _assert_warning(page, "raster_images_failed", "synthetic raster failure")


def test_vector_extraction_failure_warns_and_keeps_raster_images(
    monkeypatch: pytest.MonkeyPatch,
    asset_pdf: Path,
) -> None:
    page = _extract_with_failing_stage(
        monkeypatch,
        asset_pdf,
        "inspect_vector_drawings",
        "synthetic vector failure",
    )

    assert page.vector_drawings == ()
    assert len(page.raster_images) == 1
    _assert_warning(page, "vector_drawings_failed", "synthetic vector failure")
