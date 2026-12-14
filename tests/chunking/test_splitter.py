from __future__ import annotations

from collections import Counter
from collections.abc import Callable
from itertools import pairwise

from study_agent.chunking import (
    ChunkContentKind,
    ChunkingConfig,
    chunk_pages,
)
from study_agent.chunking.splitter import _source_pages, make_chunk_id
from study_agent.chunking.structure import _page_lines
from study_agent.cleaning.models import CleanedPage, CleaningWarning
from study_agent.extraction.models import ExtractionWarning

PageFactory = Callable[..., CleanedPage]
PagesFactory = Callable[..., tuple[CleanedPage, ...]]


def _config(**kwargs: int) -> ChunkingConfig:
    defaults = {"target_chars": 300, "max_chars": 400, "min_chars": 100, "overlap_chars": 0}
    defaults.update(kwargs)
    return ChunkingConfig(**defaults)


def test_consecutive_headings_are_not_emitted_alone(
    make_cleaned_page: PageFactory,
) -> None:
    page = make_cleaned_page("2.6  Problems\n\nProblem 2.1:  Multiplexer\n\nBody paragraph.")

    chunks = chunk_pages((page,), config=_config())

    assert len(chunks.chunks) == 1
    assert "2.6  Problems" in chunks.chunks[0].text
    assert "Problem 2.1:  Multiplexer" in chunks.chunks[0].text
    assert "Body paragraph." in chunks.chunks[0].text


def test_oversized_prose_is_split_at_sentence_boundaries(
    make_cleaned_page: PageFactory,
) -> None:
    sentences = [f"Sentence number {index} is reasonably long and complete." for index in range(12)]
    page = make_cleaned_page("\n".join(sentences))

    chunks = chunk_pages(
        (page,),
        config=_config(target_chars=220, max_chars=240, min_chars=80),
    )

    assert len(chunks.chunks) > 1
    assert all(chunk.char_count <= 240 for chunk in chunks.chunks)
    assert all(chunk.text.rstrip().endswith(".") for chunk in chunks.chunks)


def test_oversized_code_block_is_split_only_at_line_boundaries(
    make_cleaned_page: PageFactory,
) -> None:
    code_lines = [f"{index:02d}  SIGNAL value_{index}: BIT;" for index in range(1, 16)]
    source = "\n".join(code_lines)
    page = make_cleaned_page(source)

    chunks = chunk_pages(
        (page,),
        config=_config(target_chars=100, max_chars=120, min_chars=50),
    )

    assert len(chunks.chunks) > 1
    assert all(chunk.content_kind is ChunkContentKind.CODE for chunk in chunks.chunks)
    assert all(chunk.char_count <= 120 for chunk in chunks.chunks)
    assert "\n".join(chunk.text for chunk in chunks.chunks) == source
    for chunk in chunks.chunks:
        assert all(line in code_lines for line in chunk.text.split("\n"))


def test_oversized_layout_block_is_preserved_whole(
    make_cleaned_page: PageFactory,
) -> None:
    layout_lines = [f"LABEL    VALUE_{index:02d}" for index in range(12)]
    page = make_cleaned_page("\n".join(layout_lines))

    chunks = chunk_pages(
        (page,),
        config=_config(target_chars=80, max_chars=100, min_chars=40),
    )

    assert len(chunks.chunks) == 1
    chunk = chunks.chunks[0]
    assert chunk.content_kind is ChunkContentKind.LAYOUT
    assert chunk.char_count > 100
    assert all(line in chunk.text for line in layout_lines)


def test_prose_overlap_is_duplicated_with_separate_provenance(
    make_cleaned_page: PageFactory,
) -> None:
    first = "\n".join(
        [
            "First paragraph sentence one is here.",
            "First paragraph sentence two is here.",
            "First paragraph sentence three is here.",
        ]
    )
    second = "\n".join(
        [
            "Second paragraph sentence one is here.",
            "Second paragraph sentence two is here.",
            "Second paragraph sentence three is here.",
        ]
    )
    page = make_cleaned_page(f"{first}\n\n{second}")

    chunks = chunk_pages(
        (page,),
        config=_config(target_chars=180, max_chars=240, min_chars=80, overlap_chars=70),
    )

    assert len(chunks.chunks) >= 2
    later = next(chunk for chunk in chunks.chunks[1:] if chunk.overlap_chars)
    previous = chunks.chunks[later.chunk_index - 1]
    assert later.overlap_chars > 0
    assert later.overlap_source_pages
    assert previous.text.endswith(later.text[: later.overlap_chars])


def test_code_chunks_never_receive_or_donate_overlap(
    make_cleaned_page: PageFactory,
) -> None:
    prose = "\n".join(
        [
            "A prose line before the code block.",
            "Another prose line before the code block.",
        ]
    )
    code = "\n".join(f"{index:02d}  SIGNAL value_{index}: BIT;" for index in range(1, 10))
    page = make_cleaned_page(f"{prose}\n\n{code}")

    chunks = chunk_pages(
        (page,),
        config=_config(target_chars=80, max_chars=180, min_chars=40, overlap_chars=60),
    )

    code_chunks = [chunk for chunk in chunks.chunks if chunk.content_kind is ChunkContentKind.CODE]
    assert code_chunks
    assert all(chunk.overlap_chars == 0 for chunk in code_chunks)
    assert all(not chunk.overlap_source_pages for chunk in code_chunks)


def test_heading_and_layout_chunks_never_receive_overlap(
    make_cleaned_page: PageFactory,
) -> None:
    layout_lines = [f"LABEL{index:02d}  VALUE{index:02d}" for index in range(12)]
    page = make_cleaned_page(
        "First prose sentence.\n\n"
        "2.6  Problems\n\n"
        "Second prose sentence.\n\n" + "\n".join(layout_lines)
    )

    chunks = chunk_pages(
        (page,),
        config=_config(target_chars=50, max_chars=80, min_chars=10, overlap_chars=30),
    )

    heading_chunk = next(chunk for chunk in chunks.chunks if chunk.text.startswith("2.6  Problems"))
    layout_chunk = next(
        chunk for chunk in chunks.chunks if chunk.content_kind is ChunkContentKind.LAYOUT
    )
    assert heading_chunk.overlap_chars == 0
    assert layout_chunk.overlap_chars == 0
    assert not heading_chunk.overlap_source_pages
    assert not layout_chunk.overlap_source_pages


def test_overlap_does_not_duplicate_an_entire_chunk(
    make_cleaned_page: PageFactory,
) -> None:
    page = make_cleaned_page("Short prose.\n\nSecond short prose.")

    chunks = chunk_pages(
        (page,),
        config=_config(target_chars=20, max_chars=40, min_chars=1, overlap_chars=15),
    )

    assert all(chunk.overlap_chars == 0 for chunk in chunks.chunks)


def test_oversized_single_line_is_preserved_with_exact_span(
    make_cleaned_page: PageFactory,
) -> None:
    text = " ".join(f"word{index:02d}" for index in range(120))
    page = make_cleaned_page(text)

    chunks = chunk_pages(
        (page,),
        config=_config(target_chars=180, max_chars=200, min_chars=40),
    )

    assert len(chunks.chunks) == 1
    chunk = chunks.chunks[0]
    assert chunk.text == text
    assert chunk.char_count > 200
    assert (chunk.source_pages[0].line_start, chunk.source_pages[0].line_end) == (1, 1)
    assert chunk.source_pages[0].char_start == 0
    assert chunk.source_pages[0].char_end == len(text)


def test_source_page_warnings_are_filtered_by_line_span(
    make_cleaned_page: PageFactory,
) -> None:
    page = make_cleaned_page(
        "line one\n\nline two\n\nline three\n\nline four\n\nline five",
        cleaning_warnings=(
            CleaningWarning(code="outside", message="outside", line_number=1),
            CleaningWarning(code="inside", message="inside", line_number=4),
        ),
        extraction_warnings=(ExtractionWarning(code="extract", message="kept"),),
    )
    lines = _page_lines(page)

    entries = _source_pages(
        (lines[3], lines[4]),
        {1: page},
        {1: "Header"},
    )

    assert len(entries) == 1
    entry = entries[0]
    assert (entry.line_start, entry.line_end) == (4, 5)
    assert [warning.code for warning in entry.cleaning_warnings] == ["inside"]
    assert entry.extraction_warnings[0].code == "extract"
    assert entry.running_header == "Header"


def test_suspicious_characters_remain_unchanged(
    make_cleaned_page: PageFactory,
) -> None:
    source = (
        "operator (\u2018\u2018<\u00bc\u2019\u2019), buffer \u00a4, efficiently e\u2030ciently."
    )
    page = make_cleaned_page(
        source,
        cleaning_warnings=(
            CleaningWarning(
                code="suspicious_character",
                message="Preserved U+00BC.",
                line_number=1,
            ),
        ),
    )

    chunks = chunk_pages((page,), config=_config())

    assert chunks.chunks[0].text == source
    assert chunks.chunks[0].source_pages[0].cleaning_warnings[0].code == "suspicious_character"


def test_non_overlap_spans_cover_every_content_line_once(
    make_cleaned_page: PageFactory,
) -> None:
    header_warning = CleaningWarning(
        code="repeated_header_preserved",
        message="header",
    )
    pages = (
        make_cleaned_page(
            "Book 10\n\nFirst paragraph.\n\n1  ---------------------------------------\n"
            "2  LIBRARY ieee;\n3  USE ieee.std_logic_1164.all;",
            page_number=1,
            cleaning_warnings=(header_warning,),
        ),
        make_cleaned_page(
            "4  ENTITY dff IS\n5  END dff;\n\nSecond paragraph.",
            page_number=2,
        ),
    )

    chunks = chunk_pages(
        pages,
        config=_config(target_chars=120, max_chars=200, min_chars=40, overlap_chars=50),
    )

    header_lines = {1: 1}
    counts: Counter[tuple[int, int]] = Counter()
    for chunk in chunks.chunks:
        for source_page in chunk.source_pages:
            page = next(p for p in pages if p.page_number == source_page.page_number)
            page_lines = page.cleaned_text.split("\n")
            for line_number in range(source_page.line_start, source_page.line_end + 1):
                if line_number == header_lines.get(source_page.page_number):
                    continue
                if page_lines[line_number - 1].strip():
                    counts[(source_page.page_number, line_number)] += 1

    expected = {
        (page.page_number, line_number)
        for page in pages
        for line_number, text in enumerate(page.cleaned_text.split("\n"), start=1)
        if text.strip() and line_number != header_lines.get(page.page_number)
    }
    assert set(counts) == expected
    assert all(count == 1 for count in counts.values())


def test_chunk_ids_are_stable_across_runs(
    make_cleaned_page: PageFactory,
) -> None:
    page = make_cleaned_page("A paragraph.\n\nAnother paragraph.")

    first = chunk_pages((page,), config=_config())
    second = chunk_pages((page,), config=_config())

    assert [chunk.chunk_id for chunk in first.chunks] == [chunk.chunk_id for chunk in second.chunks]
    assert all(
        chunk.chunk_id
        == make_chunk_id(
            source_filename=chunk.source_filename,
            page_start=chunk.page_start,
            page_end=chunk.page_end,
            first_line_start=chunk.source_pages[0].line_start,
            text=chunk.text,
            chunking_version=chunk.chunking_version,
        )
        for chunk in first.chunks
    )


def test_page_spans_are_consecutive(
    make_cleaned_page: PageFactory,
) -> None:
    pages = (
        make_cleaned_page("Page one.", page_number=1),
        make_cleaned_page("Page two.", page_number=3),
    )

    chunks = chunk_pages(pages, config=_config())

    for chunk in chunks.chunks:
        numbers = [page.page_number for page in chunk.source_pages]
        assert all(right == left + 1 for left, right in pairwise(numbers))
