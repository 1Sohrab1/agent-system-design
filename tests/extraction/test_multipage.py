from __future__ import annotations

import json
from pathlib import Path

import pytest

from study_agent.extraction import (
    ExtractedPage,
    OutputExistsError,
    OutputFormatError,
    OutputPathError,
    PageExtractionFailure,
    PageNumberOutOfRangeError,
    PdfUnreadableError,
    default_output_path,
    extract_page,
    extract_pages,
    failures_path_for,
    page_range,
    read_extracted_pages,
    validate_page_numbers,
)

_EXPECTED_RECORD_KEYS = {
    "source_filename",
    "page_number",
    "raw_text",
    "text_blocks",
    "raster_images",
    "vector_drawings",
    "warnings",
}


def _read_json_lines(path: Path) -> list[dict[str, object]]:
    lines = path.read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines if line]


def test_page_range_is_inclusive() -> None:
    assert page_range(30, 33) == (30, 31, 32, 33)


def test_page_range_accepts_a_single_page() -> None:
    assert page_range(7, 7) == (7,)


@pytest.mark.parametrize(
    ("start", "end", "message"),
    [
        pytest.param(0, 2, "start", id="zero-start"),
        pytest.param(1, 0, "end", id="zero-end"),
        pytest.param(3, 2, "greater", id="reversed"),
    ],
)
def test_page_range_rejects_invalid_ranges(start: int, end: int, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        page_range(start, end)


@pytest.mark.parametrize(
    ("start", "end"),
    [
        pytest.param(True, 2, id="bool-start"),
        pytest.param(1.0, 2, id="float-start"),
        pytest.param(1, "2", id="str-end"),
    ],
)
def test_page_range_rejects_non_integer_bounds(start: object, end: object) -> None:
    with pytest.raises(TypeError):
        page_range(start, end)  # type: ignore[arg-type]


def test_validate_page_numbers_preserves_explicit_order() -> None:
    assert validate_page_numbers([3, 1, 2]) == (3, 1, 2)


@pytest.mark.parametrize(
    ("page_numbers", "error_type", "message"),
    [
        pytest.param([], ValueError, "at least one", id="empty"),
        pytest.param([0], ValueError, "1-based", id="zero"),
        pytest.param([-1], ValueError, "1-based", id="negative"),
        pytest.param([2, 2], ValueError, "duplicate", id="duplicate"),
        pytest.param([True], TypeError, "int", id="bool"),
        pytest.param([1.0], TypeError, "int", id="float"),
        pytest.param(["1"], TypeError, "int", id="str"),
    ],
)
def test_validate_page_numbers_rejects_invalid_input(
    page_numbers: object,
    error_type: type[Exception],
    message: str,
) -> None:
    with pytest.raises(error_type, match=message):
        validate_page_numbers(page_numbers)  # type: ignore[arg-type]


def test_default_output_path_is_predictable(tmp_path: Path) -> None:
    path = default_output_path(
        Path("data/raw/Circuit Design with VHDL.pdf"),
        output_dir=tmp_path,
    )

    assert path == tmp_path / "circuit-design-with-vhdl.pages.jsonl"


def test_failures_path_is_derived_from_output_path(tmp_path: Path) -> None:
    assert (
        failures_path_for(tmp_path / "book.pages.jsonl") == tmp_path / "book.pages.failures.jsonl"
    )


def test_extract_pages_range_writes_one_record_per_page(
    four_page_pdf: Path,
    tmp_path: Path,
) -> None:
    output = tmp_path / "pages.jsonl"

    result = extract_pages(
        four_page_pdf,
        page_range(1, 3),
        output_path=output,
        output_dir=tmp_path,
    )

    assert result.requested_pages == (1, 2, 3)
    assert result.skipped_pages == ()
    assert result.failures == ()
    assert [page.page_number for page in result.extracted_pages] == [1, 2, 3]
    assert result.failures_path.exists() is False

    records = read_extracted_pages(output)
    assert [page.page_number for page in records] == [1, 2, 3]
    for page in records:
        assert page.source_filename == "four-pages.pdf"
        assert f"Page {page.page_number} content" in page.raw_text
        assert page.text_blocks
        assert page.warnings == ()

    raw_records = _read_json_lines(output)
    assert len(raw_records) == 3
    assert set(raw_records[0]) == _EXPECTED_RECORD_KEYS
    assert raw_records[0]["source_filename"] == "four-pages.pdf"
    assert raw_records[0]["page_number"] == 1
    assert raw_records[0]["text_blocks"]


def test_extract_pages_explicit_list_uses_requested_order(
    four_page_pdf: Path,
    tmp_path: Path,
) -> None:
    result = extract_pages(
        four_page_pdf,
        [3, 1],
        output_path=tmp_path / "pages.jsonl",
        output_dir=tmp_path,
    )

    assert [page.page_number for page in result.extracted_pages] == [3, 1]
    assert [page.page_number for page in read_extracted_pages(result.output_path)] == [3, 1]


def test_failure_on_one_page_keeps_other_successes(
    monkeypatch: pytest.MonkeyPatch,
    four_page_pdf: Path,
    tmp_path: Path,
) -> None:
    def flaky_extract_page(pdf_path: str | Path, page_number: int) -> ExtractedPage:
        if page_number == 2:
            raise PdfUnreadableError(Path(pdf_path), "synthetic page damage")
        return extract_page(pdf_path, page_number)

    monkeypatch.setattr(
        "study_agent.extraction.multipage.extract_page",
        flaky_extract_page,
    )

    result = extract_pages(
        four_page_pdf,
        page_range(1, 3),
        output_path=tmp_path / "pages.jsonl",
        output_dir=tmp_path,
    )

    assert [page.page_number for page in result.extracted_pages] == [1, 3]
    assert len(result.failures) == 1

    failure = result.failures[0]
    assert isinstance(failure, PageExtractionFailure)
    assert failure.page_number == 2
    assert failure.error_type == "PdfUnreadableError"
    assert "synthetic page damage" in failure.message

    assert [page.page_number for page in read_extracted_pages(result.output_path)] == [1, 3]
    failure_records = _read_json_lines(result.failures_path)
    assert len(failure_records) == 1
    assert failure_records[0]["page_number"] == 2
    assert failure_records[0]["error_type"] == "PdfUnreadableError"


def test_resume_appends_only_missing_pages(
    four_page_pdf: Path,
    tmp_path: Path,
) -> None:
    output = tmp_path / "pages.jsonl"

    first = extract_pages(
        four_page_pdf,
        page_range(1, 2),
        output_path=output,
        output_dir=tmp_path,
    )
    assert [page.page_number for page in first.extracted_pages] == [1, 2]

    second = extract_pages(
        four_page_pdf,
        page_range(1, 4),
        output_path=output,
        output_dir=tmp_path,
        resume=True,
    )

    assert second.skipped_pages == (1, 2)
    assert [page.page_number for page in second.extracted_pages] == [3, 4]
    assert [page.page_number for page in read_extracted_pages(output)] == [1, 2, 3, 4]


def test_existing_output_is_not_overwritten(
    four_page_pdf: Path,
    tmp_path: Path,
) -> None:
    output = tmp_path / "pages.jsonl"
    output.write_text("existing content\n", encoding="utf-8")

    with pytest.raises(OutputExistsError):
        extract_pages(
            four_page_pdf,
            [1],
            output_path=output,
            output_dir=tmp_path,
        )

    assert output.read_text(encoding="utf-8") == "existing content\n"


def test_output_outside_output_directory_is_rejected(
    four_page_pdf: Path,
    tmp_path: Path,
) -> None:
    forbidden = tmp_path / "elsewhere.jsonl"

    with pytest.raises(OutputPathError):
        extract_pages(
            four_page_pdf,
            [1],
            output_path=forbidden,
            output_dir=tmp_path / "processed",
        )

    assert forbidden.exists() is False


def test_page_outside_pdf_is_rejected_before_writing(
    two_page_pdf: Path,
    tmp_path: Path,
) -> None:
    output = tmp_path / "pages.jsonl"

    with pytest.raises(PageNumberOutOfRangeError):
        extract_pages(
            two_page_pdf,
            [1, 3],
            output_path=output,
            output_dir=tmp_path,
        )

    assert output.exists() is False


def test_empty_selection_is_rejected_before_writing(
    four_page_pdf: Path,
    tmp_path: Path,
) -> None:
    output = tmp_path / "pages.jsonl"

    with pytest.raises(ValueError, match="at least one"):
        extract_pages(
            four_page_pdf,
            [],
            output_path=output,
            output_dir=tmp_path,
        )

    assert output.exists() is False


def test_resume_rejects_corrupt_existing_output(
    four_page_pdf: Path,
    tmp_path: Path,
) -> None:
    output = tmp_path / "pages.jsonl"
    output.write_text("{not json}\n", encoding="utf-8")

    with pytest.raises(OutputFormatError):
        extract_pages(
            four_page_pdf,
            [1],
            output_path=output,
            output_dir=tmp_path,
            resume=True,
        )

    assert output.read_text(encoding="utf-8") == "{not json}\n"
