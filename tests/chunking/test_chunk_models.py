from __future__ import annotations

import pytest
from pydantic import ValidationError

from study_agent.chunking import Chunk, ChunkContentKind, ChunkingConfig, ChunkSourcePage
from study_agent.chunking.splitter import make_chunk_id


def _source_page(page_number: int = 1) -> ChunkSourcePage:
    return ChunkSourcePage(
        page_number=page_number,
        source_raw_sha256="a" * 64,
        line_start=1,
        line_end=2,
        char_start=0,
        char_end=10,
        extraction_warnings=(),
        cleaning_warnings=(),
    )


def _chunk(source_pages: tuple[ChunkSourcePage, ...], text: str = "0123456789") -> Chunk:
    return Chunk(
        chunk_id="b" * 64,
        chunk_index=0,
        chunking_version="1",
        source_filename="book.pdf",
        page_start=source_pages[0].page_number,
        page_end=source_pages[-1].page_number,
        text=text,
        char_count=len(text),
        content_kind=ChunkContentKind.PROSE,
        heading_path=(),
        overlap_chars=0,
        source_pages=source_pages,
    )


def test_config_defaults_match_character_budget() -> None:
    config = ChunkingConfig()

    assert config.target_chars == 1200
    assert config.max_chars == 1600
    assert config.min_chars == 400
    assert config.overlap_chars == 150


@pytest.mark.parametrize(
    "kwargs",
    [
        {"min_chars": 500, "target_chars": 400},
        {"target_chars": 2000, "max_chars": 1600},
        {"overlap_chars": 1200, "target_chars": 1200},
    ],
)
def test_config_rejects_invalid_limits(kwargs: dict[str, int]) -> None:
    with pytest.raises(ValidationError):
        ChunkingConfig(**kwargs)


def test_chunk_rejects_non_consecutive_page_spans() -> None:
    with pytest.raises(ValidationError, match="consecutive"):
        _chunk((_source_page(1), _source_page(3)))


def test_chunk_requires_char_count_to_match_text() -> None:
    with pytest.raises(ValidationError, match="char_count"):
        Chunk(
            chunk_id="b" * 64,
            chunk_index=0,
            chunking_version="1",
            source_filename="book.pdf",
            page_start=1,
            page_end=1,
            text="abc",
            char_count=4,
            content_kind=ChunkContentKind.PROSE,
            heading_path=(),
            overlap_chars=0,
            source_pages=(_source_page(),),
        )


def test_chunk_accepts_separate_overlap_provenance() -> None:
    chunk = _chunk(
        (_source_page(2),),
    ).model_copy(
        update={
            "overlap_source_pages": (_source_page(1),),
            "overlap_chars": 10,
        }
    )

    assert chunk.source_pages[0].page_number == 2
    assert chunk.overlap_source_pages[0].page_number == 1


def test_chunk_id_is_deterministic_and_independent_of_position() -> None:
    first = make_chunk_id(
        source_filename="book.pdf",
        page_start=30,
        page_end=31,
        first_line_start=3,
        text="alpha",
    )
    second = make_chunk_id(
        source_filename="book.pdf",
        page_start=30,
        page_end=31,
        first_line_start=3,
        text="alpha",
    )
    moved = make_chunk_id(
        source_filename="book.pdf",
        page_start=30,
        page_end=31,
        first_line_start=3,
        text="beta",
    )

    assert first == second
    assert first != moved
    assert len(first) == 64
