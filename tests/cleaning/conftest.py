from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import pytest

from study_agent.extraction.models import ExtractedPage, ExtractionWarning

PageFactory = Callable[..., ExtractedPage]
RawJsonlWriter = Callable[[Path, tuple[ExtractedPage, ...]], Path]


@pytest.fixture
def make_page() -> PageFactory:
    def factory(
        text: str,
        *,
        page_number: int = 1,
        source_filename: str = "book.pdf",
        warnings: tuple[ExtractionWarning, ...] = (),
    ) -> ExtractedPage:
        return ExtractedPage(
            source_filename=source_filename,
            page_number=page_number,
            raw_text=text,
            text_blocks=(),
            raster_images=(),
            vector_drawings=(),
            warnings=warnings,
        )

    return factory


@pytest.fixture
def write_raw_jsonl() -> RawJsonlWriter:
    def write(path: Path, pages: tuple[ExtractedPage, ...]) -> Path:
        path.write_text(
            "\n".join(page.model_dump_json() for page in pages) + "\n",
            encoding="utf-8",
        )
        return path

    return write
