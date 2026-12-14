from __future__ import annotations

from collections.abc import Callable

from study_agent.chunking import ChunkingConfig, chunk_pages
from study_agent.chunking.structure import UnitKind, parse_pages
from study_agent.cleaning.models import CleanedPage, CleaningWarning

PageFactory = Callable[..., CleanedPage]
PagesFactory = Callable[..., tuple[CleanedPage, ...]]


def test_section_and_example_headings_build_path(
    make_cleaned_page: PageFactory,
) -> None:
    page = make_cleaned_page(
        "2.4 ARCHITECTURE\n\n"
        "The architecture body.\n\n"
        "Example 2.1:  DFF with Asynchronous Reset\n\n"
        "An example paragraph."
    )

    document = parse_pages((page,))

    assert [unit.kind for unit in document.units] == [
        UnitKind.HEADING,
        UnitKind.PROSE,
        UnitKind.HEADING,
        UnitKind.PROSE,
    ]
    assert document.units[-1].heading_path == (
        "2.4 ARCHITECTURE",
        "Example 2.1: DFF with Asynchronous Reset",
    )


def test_reordered_chapter_title_is_detected_conservatively(
    make_cleaned_page: PageFactory,
) -> None:
    page = make_cleaned_page(
        "    Data Types3\n\nChapter introduction.\n\n3.1  Pre-Defined Data Types\n\nSection body."
    )

    document = parse_pages((page,))

    assert document.units[0].kind is UnitKind.HEADING
    assert document.units[0].text == "    Data Types3"
    assert document.units[2].heading_path == (
        "Data Types3",
        "3.1 Pre-Defined Data Types",
    )


def test_running_header_with_cleaning_warning_is_excluded(
    make_cleaned_page: PageFactory,
) -> None:
    page = make_cleaned_page(
        "Code Structure 17\n\nBody text.",
        cleaning_warnings=(
            CleaningWarning(
                code="repeated_header_preserved",
                message="Preserved repeated header candidate.",
            ),
        ),
    )

    document = parse_pages((page,))

    assert document.pages[0].running_header == "Code Structure 17"
    assert all("Code Structure 17" not in unit.text for unit in document.units)


def test_chapter_title_without_warning_is_not_a_running_header(
    make_cleaned_page: PageFactory,
) -> None:
    page = make_cleaned_page("    Data Types3\n\nChapter introduction.")

    document = parse_pages((page,))

    assert document.pages[0].running_header is None
    assert document.units[0].text == "    Data Types3"


def test_single_semicolon_or_operator_is_not_enough_for_code(
    make_cleaned_page: PageFactory,
) -> None:
    page = make_cleaned_page(
        "A prose clause; another clause.\n\n"
        "Use the <= relation in prose.\n\n"
        "SIGNAL x: BIT;\n\n"
        "SIGNAL y: BIT;"
    )

    document = parse_pages((page,))

    assert [unit.kind for unit in document.units] == [
        UnitKind.PROSE,
        UnitKind.PROSE,
        UnitKind.CODE,
        UnitKind.CODE,
    ]


def test_code_continuation_across_pages_is_merged(
    make_cleaned_page: PageFactory,
) -> None:
    first = make_cleaned_page(
        "1  ---------------------------------------\n"
        "2  LIBRARY ieee;\n"
        "3  USE ieee.std_logic_1164.all;",
        page_number=31,
    )
    second = make_cleaned_page(
        "4  ENTITY dff IS\n5  END dff;",
        page_number=32,
    )

    document = parse_pages((first, second))

    assert len(document.units) == 1
    code = document.units[0]
    assert code.kind is UnitKind.CODE
    assert [line.page_number for line in code.lines] == [31, 31, 31, 32, 32]
    assert "LIBRARY ieee;" in code.text
    assert "END dff;" in code.text


def test_caption_is_classified_as_layout_not_prose(
    make_cleaned_page: PageFactory,
) -> None:
    page = make_cleaned_page("Figure 2.5\nDFF with asynchronous reset.\n\nBody text.")

    document = parse_pages((page,))

    assert document.units[0].kind is UnitKind.LAYOUT


def test_page_gap_prevents_cross_page_chunk(
    make_cleaned_page: PageFactory,
) -> None:
    pages = (
        make_cleaned_page("First page prose.", page_number=30),
        make_cleaned_page("Third page prose.", page_number=32),
    )

    result = chunk_pages(pages)

    assert len(result.chunks) == 2
    assert all(chunk.page_start == chunk.page_end for chunk in result.chunks)


def test_empty_page_is_skipped_with_warning(
    make_cleaned_page: PageFactory,
) -> None:
    pages = (
        make_cleaned_page("   \n\n", page_number=1),
        make_cleaned_page("Body text.", page_number=2),
    )

    result = chunk_pages(
        pages,
        config=ChunkingConfig(
            target_chars=50,
            max_chars=80,
            min_chars=1,
            overlap_chars=0,
        ),
    )

    assert result.skipped_empty_pages == (1,)
    assert any(warning.code == "empty_page_skipped" for warning in result.warnings)
