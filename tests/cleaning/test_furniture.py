from __future__ import annotations

from collections.abc import Callable

import pytest

from study_agent.cleaning.furniture import PageFurniture, detect_page_furniture
from study_agent.cleaning.pipeline import clean_pages
from study_agent.extraction.models import ExtractedPage

PageFactory = Callable[..., ExtractedPage]


def _pages(make_page: PageFactory, texts: list[str]) -> tuple[ExtractedPage, ...]:
    return tuple(make_page(text, page_number=index) for index, text in enumerate(texts, start=1))


def test_exact_repeated_footer_is_removed(make_page: PageFactory) -> None:
    pages = _pages(
        make_page,
        ["alpha\nbody\nTLFeBOOK", "beta\nbody\nTLFeBOOK", "gamma\nbody\nTLFeBOOK"],
    )

    furniture = detect_page_furniture(pages)
    cleaned = clean_pages(pages)

    assert furniture.removable_footers == frozenset({"TLFeBOOK"})
    assert furniture.preserved_header_templates == frozenset()
    assert furniture.preserved_footer_templates == frozenset()
    for page in cleaned:
        assert "TLFeBOOK" not in page.cleaned_text
        assert any(
            transformation.name == "remove_repeated_footer"
            for transformation in page.transformations
        )


def test_repeated_chapter_title_header_is_preserved_with_warning(
    make_page: PageFactory,
) -> None:
    pages = _pages(
        make_page,
        ["Chapter 2\nbody alpha", "Chapter 2\nbody beta", "Chapter 2\nbody gamma"],
    )

    furniture = detect_page_furniture(pages)
    cleaned = clean_pages(pages)

    assert furniture.removable_footers == frozenset()
    assert furniture.preserved_header_templates == frozenset({"Chapter #"})
    for page in cleaned:
        assert page.cleaned_text.startswith("Chapter 2")
        assert [warning.code for warning in page.cleaning_warnings] == ["repeated_header_preserved"]


def test_running_header_templates_with_page_numbers_are_preserved(
    make_page: PageFactory,
) -> None:
    pages = _pages(
        make_page,
        [
            "Code Structure 17\nbody alpha",
            "18 Chapter 2\nbody beta",
            "Code Structure 19\nbody gamma",
            "20 Chapter 2\nbody delta",
        ],
    )

    furniture = detect_page_furniture(pages)

    assert furniture.preserved_header_templates == frozenset({"Code Structure #", "# Chapter #"})
    assert furniture.removable_footers == frozenset()


def test_code_like_repeated_footer_is_preserved_with_warning(
    make_page: PageFactory,
) -> None:
    divider = "1 ---------------------------------------"
    pages = _pages(
        make_page,
        [f"alpha\nbody\n{divider}", f"beta\nbody\n{divider}", f"gamma\nbody\n{divider}"],
    )

    furniture = detect_page_furniture(pages)
    cleaned = clean_pages(pages)

    assert furniture.removable_footers == frozenset()
    assert furniture.preserved_footer_templates == frozenset(
        {"# ---------------------------------------"}
    )
    for page in cleaned:
        assert divider in page.cleaned_text
        assert any(
            warning.code == "repeated_footer_preserved" for warning in page.cleaning_warnings
        )


def test_short_repeated_footer_is_preserved_with_warning(make_page: PageFactory) -> None:
    pages = _pages(
        make_page,
        ["alpha\nbody\nclk", "beta\nbody\nclk", "gamma\nbody\nclk"],
    )

    furniture = detect_page_furniture(pages)
    cleaned = clean_pages(pages)

    assert furniture.removable_footers == frozenset()
    for page in cleaned:
        assert page.cleaned_text.endswith("clk")
        assert any(
            warning.code == "repeated_footer_preserved" for warning in page.cleaning_warnings
        )


@pytest.mark.parametrize(
    "footer",
    ["VHDL", "IEEE", "CLOCK", "12BEGIN", "DFF", "1 BEGIN"],
)
def test_technical_single_token_footer_is_preserved_with_warning(
    make_page: PageFactory,
    footer: str,
) -> None:
    pages = _pages(
        make_page,
        [
            f"alpha\nbody\n{footer}",
            f"beta\nbody\n{footer}",
            f"gamma\nbody\n{footer}",
        ],
    )

    furniture = detect_page_furniture(pages)
    cleaned = clean_pages(pages)

    assert furniture.removable_footers == frozenset()
    for page in cleaned:
        assert page.cleaned_text.endswith(footer)
        assert any(
            warning.code == "repeated_footer_preserved" for warning in page.cleaning_warnings
        )


def test_standalone_page_number_footer_is_preserved_with_warning(
    make_page: PageFactory,
) -> None:
    pages = _pages(
        make_page,
        ["alpha\nbody\n17", "beta\nbody\n18", "gamma\nbody\n19"],
    )

    furniture = detect_page_furniture(pages)
    cleaned = clean_pages(pages)

    assert furniture.removable_footers == frozenset()
    assert furniture.preserved_footer_templates == frozenset({"#"})
    for page in cleaned:
        assert any(
            warning.code == "repeated_footer_preserved" for warning in page.cleaning_warnings
        )


def test_multi_word_repeated_footer_is_preserved_with_warning(
    make_page: PageFactory,
) -> None:
    pages = _pages(
        make_page,
        [
            "alpha\nbody\nCopyright 2020",
            "beta\nbody\nCopyright 2020",
            "gamma\nbody\nCopyright 2020",
        ],
    )

    furniture = detect_page_furniture(pages)
    cleaned = clean_pages(pages)

    assert furniture.removable_footers == frozenset()
    for page in cleaned:
        assert "Copyright 2020" in page.cleaned_text
        assert any(
            warning.code == "repeated_footer_preserved" for warning in page.cleaning_warnings
        )


def test_repeated_body_line_is_not_treated_as_furniture(make_page: PageFactory) -> None:
    pages = _pages(
        make_page,
        [
            "alpha\nExample\nbody one",
            "beta\nExample\nbody two",
            "gamma\nExample\nbody three",
        ],
    )

    furniture = detect_page_furniture(pages)

    assert furniture == PageFurniture()


def test_footer_on_only_some_pages_is_not_removed(make_page: PageFactory) -> None:
    pages = _pages(
        make_page,
        ["alpha\nbody\nTLFeBOOK", "beta\nbody\nTLFeBOOK", "gamma\nbody\nfooter"],
    )

    furniture = detect_page_furniture(pages)

    assert furniture.removable_footers == frozenset()


def test_single_page_has_no_cross_page_furniture(make_page: PageFactory) -> None:
    pages = _pages(make_page, ["alpha\nbody\nTLFeBOOK"])

    furniture = detect_page_furniture(pages)

    assert furniture == PageFurniture()
