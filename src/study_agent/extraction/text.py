"""Raw page text and text-block extraction."""

from __future__ import annotations

from typing import cast

import pymupdf

from study_agent.extraction.models import BoundingBox, TextBlock

_TEXT_BLOCK_TYPE = 0


def extract_raw_text(page: pymupdf.Page) -> str:
    """Return the page's text using the benchmarked sorted text mode.

    The returned string is passed through unchanged, including any corrupted
    symbols, ligatures, or control characters present in the PDF text layer.
    """

    # PyMuPDF 2.2 ships py.typed but leaves get_text unannotated.
    return cast(str, page.get_text("text", sort=True))  # type: ignore[no-untyped-call]


def extract_text_blocks(page: pymupdf.Page) -> tuple[TextBlock, ...]:
    """Return non-empty text blocks with their page-coordinate bounding boxes."""

    raw_blocks = cast(
        "list[tuple[float, float, float, float, str, int, int]]",
        page.get_text("blocks", sort=True),  # type: ignore[no-untyped-call]
    )
    blocks: list[TextBlock] = []
    for x0, y0, x1, y1, text, block_number, block_type in raw_blocks:
        if block_type != _TEXT_BLOCK_TYPE or not text.strip():
            continue
        blocks.append(
            TextBlock(
                text=text,
                bounding_box=BoundingBox(x0=x0, y0=y0, x1=x1, y1=y1),
                block_number=block_number,
                line_count=len(text.splitlines()),
            )
        )
    return tuple(blocks)
