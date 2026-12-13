from __future__ import annotations

import hashlib
from collections.abc import Callable
from pathlib import Path

import pytest

from study_agent.cleaning import (
    CleanedOutputExistsError,
    CleanedOutputPathError,
    CleanedPage,
    CleaningInputError,
    clean_jsonl,
    clean_page,
    clean_pages,
    default_cleaned_output_path,
    read_cleaned_pages,
    summarize,
    write_cleaned_pages,
)
from study_agent.extraction.models import ExtractedPage, ExtractionWarning

PageFactory = Callable[..., ExtractedPage]
RawWriter = Callable[[Path, tuple[ExtractedPage, ...]], Path]


def test_clean_page_preserves_source_identity_and_metadata(make_page: PageFactory) -> None:
    extraction_warning = ExtractionWarning(code="text_blocks_failed", message="boom")
    page = make_page(
        "  Line one  \n\n\nLine two",
        page_number=30,
        source_filename="Circuit Design with VHDL.pdf",
        warnings=(extraction_warning,),
    )

    cleaned = clean_page(page)

    assert cleaned.source_filename == "Circuit Design with VHDL.pdf"
    assert cleaned.page_number == 30
    assert cleaned.source_raw_sha256 == hashlib.sha256(page.raw_text.encode("utf-8")).hexdigest()
    assert cleaned.extraction_warnings == (extraction_warning,)
    assert cleaned.cleaned_text == "  Line one\n\nLine two"


def test_clean_pages_preserves_order_and_removes_shared_footer(
    make_page: PageFactory,
) -> None:
    pages = (
        make_page("Alpha\nbody\nTLFeBOOK", page_number=31),
        make_page("Beta\nbody\nTLFeBOOK", page_number=30),
    )

    cleaned = clean_pages(pages)

    assert [page.page_number for page in cleaned] == [31, 30]
    assert all("TLFeBOOK" not in page.cleaned_text for page in cleaned)


def test_clean_pages_rejects_empty_input() -> None:
    with pytest.raises(ValueError, match="at least one"):
        clean_pages([])


def test_clean_page_applies_ligatures_and_persian_normalization(
    make_page: PageFactory,
) -> None:
    page = make_page("\ufb01 \ufb02 \ufb01le\n\u064a\u0643")

    cleaned = clean_page(page)

    assert cleaned.cleaned_text == "fi fl file\n\u06cc\u06a9"


def test_clean_page_preserves_vhdl_indentation_and_operators(
    make_page: PageFactory,
) -> None:
    code = (
        "1  ---------------------------------------\n"
        "2  ENTITY dff IS\n"
        "3     PORT ( d, clk, rst: IN STD_LOGIC;\n"
        "4            q: OUT STD_LOGIC);"
    )

    cleaned = clean_page(make_page(code))

    assert cleaned.cleaned_text == code


def test_clean_page_preserves_math_symbols_and_typography(
    make_page: PageFactory,
) -> None:
    source = "x := 2#1010#; a <= b; \u20180\u2019 \u2013 \u2014"

    cleaned = clean_page(make_page(source))

    assert cleaned.cleaned_text == source


def test_suspicious_characters_are_preserved_with_warnings(make_page: PageFactory) -> None:
    source = "a\x02b x \u00bc y d\u00a4 e\u2030ciently"
    page = make_page(source)

    cleaned = clean_page(page)

    assert cleaned.cleaned_text == source
    assert [warning.code for warning in cleaned.cleaning_warnings] == ["suspicious_character"] * 4
    messages = " ".join(warning.message for warning in cleaned.cleaning_warnings)
    assert "U+0002" in messages
    assert "U+00BC" in messages
    assert "U+00A4" in messages
    assert "U+2030" in messages


def test_unusual_whitespace_is_preserved_with_warnings(make_page: PageFactory) -> None:
    source = "a\x0bb\x0cc\x1cd\x85e\xa0f\x02g\x7fh"

    cleaned = clean_page(make_page(source))

    assert cleaned.cleaned_text == source
    messages = " ".join(warning.message for warning in cleaned.cleaning_warnings)
    for code_point in (
        "U+0002",
        "U+000B",
        "U+000C",
        "U+001C",
        "U+007F",
        "U+0085",
        "U+00A0",
    ):
        assert code_point in messages


def test_clean_page_collapses_excess_blank_lines_and_keeps_paragraphs(
    make_page: PageFactory,
) -> None:
    page = make_page("Paragraph one.\n\n\n\nParagraph two.\n\n\n1  code\n2  code")

    cleaned = clean_page(page)

    assert cleaned.cleaned_text == "Paragraph one.\n\nParagraph two.\n\n1  code\n2  code"


def test_cleaned_page_round_trips_through_json(make_page: PageFactory) -> None:
    cleaned = clean_page(make_page("text"))

    restored = CleanedPage.model_validate_json(cleaned.model_dump_json())

    assert restored == cleaned


def test_summarize_aggregates_warnings_and_transformations(make_page: PageFactory) -> None:
    cleaned = clean_pages(
        (
            make_page("alpha\nbody\nTLFeBOOK"),
            make_page("beta \u00bc\nbody\nTLFeBOOK"),
        )
    )

    statistics = summarize(cleaned)

    assert statistics.page_count == 2
    assert statistics.warning_count == 1
    assert statistics.pages_with_warnings == 1
    transformation_counts = {
        transformation.name: transformation.occurrences
        for transformation in statistics.transformations
    }
    assert transformation_counts["remove_repeated_footer"] == 2


def test_default_cleaned_output_path_is_predictable(
    make_page: PageFactory,
    tmp_path: Path,
) -> None:
    pages = (make_page("text", source_filename="Circuit Design with VHDL.pdf"),)

    path = default_cleaned_output_path(pages, output_dir=tmp_path)

    assert path == tmp_path / "circuit-design-with-vhdl.cleaned.jsonl"


def test_default_cleaned_output_path_rejects_multiple_sources(
    make_page: PageFactory,
    tmp_path: Path,
) -> None:
    pages = (
        make_page("a", source_filename="one.pdf"),
        make_page("b", page_number=2, source_filename="two.pdf"),
    )

    with pytest.raises(ValueError, match="single source_filename"):
        default_cleaned_output_path(pages, output_dir=tmp_path)


def test_clean_jsonl_writes_output_and_leaves_input_unchanged(
    make_page: PageFactory,
    write_raw_jsonl: RawWriter,
    tmp_path: Path,
) -> None:
    raw = write_raw_jsonl(
        tmp_path / "raw.jsonl",
        (
            make_page(
                "alpha\nbody\nTLFeBOOK",
                page_number=30,
                source_filename="Circuit Design with VHDL.pdf",
            ),
            make_page(
                "beta\nbody\nTLFeBOOK",
                page_number=31,
                source_filename="Circuit Design with VHDL.pdf",
            ),
        ),
    )
    before = raw.read_bytes()
    output = tmp_path / "cleaned.jsonl"

    run = clean_jsonl(raw, output_path=output, output_dir=tmp_path)

    assert raw.read_bytes() == before
    assert run.output_path == output.resolve()
    assert run.statistics.page_count == 2
    records = read_cleaned_pages(output)
    assert [page.page_number for page in records] == [30, 31]
    assert all(page.source_filename == "Circuit Design with VHDL.pdf" for page in records)
    assert all("TLFeBOOK" not in page.cleaned_text for page in records)


def test_clean_jsonl_uses_default_output_path(
    make_page: PageFactory,
    write_raw_jsonl: RawWriter,
    tmp_path: Path,
) -> None:
    raw = write_raw_jsonl(
        tmp_path / "raw.jsonl",
        (make_page("text", source_filename="Circuit Design with VHDL.pdf"),),
    )

    run = clean_jsonl(raw, output_dir=tmp_path)

    assert run.output_path == tmp_path / "circuit-design-with-vhdl.cleaned.jsonl"
    assert run.output_path.exists()


def test_clean_jsonl_protects_existing_output(
    make_page: PageFactory,
    write_raw_jsonl: RawWriter,
    tmp_path: Path,
) -> None:
    raw = write_raw_jsonl(tmp_path / "raw.jsonl", (make_page("text"),))
    output = tmp_path / "cleaned.jsonl"
    output.write_text("existing content\n", encoding="utf-8")

    with pytest.raises(CleanedOutputExistsError):
        clean_jsonl(raw, output_path=output, output_dir=tmp_path)

    assert output.read_text(encoding="utf-8") == "existing content\n"


def test_clean_jsonl_rejects_output_outside_output_directory(
    make_page: PageFactory,
    write_raw_jsonl: RawWriter,
    tmp_path: Path,
) -> None:
    raw = write_raw_jsonl(tmp_path / "raw.jsonl", (make_page("text"),))
    forbidden = tmp_path / "outside.jsonl"

    with pytest.raises(CleanedOutputPathError):
        clean_jsonl(
            raw,
            output_path=forbidden,
            output_dir=tmp_path / "processed",
        )

    assert forbidden.exists() is False


def test_clean_jsonl_rejects_missing_input(tmp_path: Path) -> None:
    raw = tmp_path / "missing.jsonl"
    output = tmp_path / "cleaned.jsonl"

    with pytest.raises(CleaningInputError) as exc_info:
        clean_jsonl(raw, output_path=output, output_dir=tmp_path)

    assert isinstance(exc_info.value.__cause__, FileNotFoundError)
    assert output.exists() is False


def test_clean_jsonl_wraps_permission_error(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    def fail(_path: Path) -> tuple[ExtractedPage, ...]:
        raise PermissionError("permission denied")

    monkeypatch.setattr("study_agent.cleaning.pipeline.read_extracted_pages", fail)
    output = tmp_path / "cleaned.jsonl"

    with pytest.raises(CleaningInputError) as exc_info:
        clean_jsonl(tmp_path / "raw.jsonl", output_path=output, output_dir=tmp_path)

    assert isinstance(exc_info.value.__cause__, PermissionError)
    assert output.exists() is False


def test_clean_jsonl_rejects_invalid_utf8(tmp_path: Path) -> None:
    raw = tmp_path / "raw.jsonl"
    raw.write_bytes(b"\xff\xfe\n")
    output = tmp_path / "cleaned.jsonl"

    with pytest.raises(CleaningInputError) as exc_info:
        clean_jsonl(raw, output_path=output, output_dir=tmp_path)

    assert isinstance(exc_info.value.__cause__, UnicodeDecodeError)
    assert output.exists() is False


def test_clean_jsonl_rejects_invalid_record_schema(
    tmp_path: Path,
) -> None:
    raw = tmp_path / "raw.jsonl"
    raw.write_text('{"page_number": 1}\n', encoding="utf-8")

    with pytest.raises(CleaningInputError, match="valid extracted page"):
        clean_jsonl(raw, output_path=tmp_path / "cleaned.jsonl", output_dir=tmp_path)


def test_clean_jsonl_rejects_malformed_input(tmp_path: Path) -> None:
    raw = tmp_path / "bad.jsonl"
    raw.write_text("{not json}\n", encoding="utf-8")

    with pytest.raises(CleaningInputError):
        clean_jsonl(raw, output_path=tmp_path / "cleaned.jsonl", output_dir=tmp_path)


def test_clean_jsonl_rejects_empty_input(tmp_path: Path) -> None:
    raw = tmp_path / "empty.jsonl"
    raw.write_text("", encoding="utf-8")

    with pytest.raises(CleaningInputError, match="no page records"):
        clean_jsonl(raw, output_path=tmp_path / "cleaned.jsonl", output_dir=tmp_path)


def test_clean_jsonl_rejects_mixed_source_filenames(
    make_page: PageFactory,
    write_raw_jsonl: RawWriter,
    tmp_path: Path,
) -> None:
    raw = write_raw_jsonl(
        tmp_path / "raw.jsonl",
        (
            make_page("a", source_filename="one.pdf"),
            make_page("b", page_number=2, source_filename="two.pdf"),
        ),
    )

    with pytest.raises(CleaningInputError, match="single source_filename"):
        clean_jsonl(raw, output_dir=tmp_path)


def test_clean_jsonl_is_deterministic(
    make_page: PageFactory,
    write_raw_jsonl: RawWriter,
    tmp_path: Path,
) -> None:
    raw = write_raw_jsonl(
        tmp_path / "raw.jsonl",
        (
            make_page("\ufb01rst \u064a\nbody\nTLFeBOOK", page_number=1),
            make_page("second \u0643\nbody\nTLFeBOOK", page_number=2),
        ),
    )
    first = tmp_path / "first.jsonl"
    second = tmp_path / "second.jsonl"

    clean_jsonl(raw, output_path=first, output_dir=tmp_path)
    clean_jsonl(raw, output_path=second, output_dir=tmp_path)

    assert first.read_bytes() == second.read_bytes()


def test_write_cleaned_pages_rejects_empty_iterable(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="at least one"):
        write_cleaned_pages([], tmp_path / "cleaned.jsonl", output_dir=tmp_path)


def test_write_cleaned_pages_publishes_without_temp_leftovers(
    make_page: PageFactory,
    tmp_path: Path,
) -> None:
    cleaned = clean_pages((make_page("text"),))
    output = tmp_path / "cleaned.jsonl"

    result = write_cleaned_pages(cleaned, output, output_dir=tmp_path)

    assert result == output.resolve()
    assert output.exists()
    assert list(tmp_path.glob(".*.tmp")) == []


def test_write_cleaned_pages_cleans_temp_file_on_write_failure(
    monkeypatch: pytest.MonkeyPatch,
    make_page: PageFactory,
    tmp_path: Path,
) -> None:
    cleaned = clean_pages((make_page("text"),))
    output = tmp_path / "cleaned.jsonl"

    def fail(_handle: object, _pages: object) -> None:
        raise OSError("disk full")

    monkeypatch.setattr("study_agent.cleaning.pipeline._write_cleaned_jsonl", fail)

    with pytest.raises(OSError, match="disk full"):
        write_cleaned_pages(cleaned, output, output_dir=tmp_path)

    assert output.exists() is False
    assert list(tmp_path.glob(".*.tmp")) == []


def test_write_cleaned_pages_protects_concurrent_destination(
    monkeypatch: pytest.MonkeyPatch,
    make_page: PageFactory,
    tmp_path: Path,
) -> None:
    cleaned = clean_pages((make_page("text"),))
    output = tmp_path / "cleaned.jsonl"

    def fail_link(_source: Path, _destination: Path) -> None:
        raise FileExistsError

    monkeypatch.setattr("study_agent.cleaning.pipeline.os.link", fail_link)

    with pytest.raises(CleanedOutputExistsError):
        write_cleaned_pages(cleaned, output, output_dir=tmp_path)

    assert output.exists() is False
    assert list(tmp_path.glob(".*.tmp")) == []


def test_read_cleaned_pages_rejects_empty_file(tmp_path: Path) -> None:
    path = tmp_path / "cleaned.jsonl"
    path.write_text("", encoding="utf-8")

    with pytest.raises(CleaningInputError, match="no cleaned page records"):
        read_cleaned_pages(path)


def test_read_cleaned_pages_rejects_invalid_utf8(tmp_path: Path) -> None:
    path = tmp_path / "cleaned.jsonl"
    path.write_bytes(b"\xff\xfe\n")

    with pytest.raises(CleaningInputError) as exc_info:
        read_cleaned_pages(path)

    assert isinstance(exc_info.value.__cause__, UnicodeDecodeError)


def test_read_cleaned_pages_rejects_corrupt_file(tmp_path: Path) -> None:
    path = tmp_path / "cleaned.jsonl"
    path.write_text("{not json}\n", encoding="utf-8")

    with pytest.raises(CleaningInputError, match="valid cleaned page"):
        read_cleaned_pages(path)


def test_read_cleaned_pages_rejects_missing_file(tmp_path: Path) -> None:
    with pytest.raises(CleaningInputError):
        read_cleaned_pages(tmp_path / "missing.jsonl")
