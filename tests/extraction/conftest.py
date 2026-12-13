from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import pymupdf
import pytest

PageWriter = Callable[[pymupdf.Page], None]

PAGE_WIDTH = 300
PAGE_HEIGHT = 400


def build_pdf(
    path: Path,
    writers: list[PageWriter] | None = None,
    page_count: int = 1,
) -> Path:
    """Write a small synthetic PDF and return its path."""

    document = pymupdf.open()
    try:
        if writers is None:
            for _ in range(page_count):
                document.new_page(width=PAGE_WIDTH, height=PAGE_HEIGHT)
        else:
            for writer in writers:
                page = document.new_page(width=PAGE_WIDTH, height=PAGE_HEIGHT)
                writer(page)
        document.save(path)
    finally:
        document.close()  # type: ignore[no-untyped-call]
    return path


@pytest.fixture
def two_page_pdf(tmp_path: Path) -> Path:
    def first(page: pymupdf.Page) -> None:
        page.insert_text((50, 60), "First page content")

    def second(page: pymupdf.Page) -> None:
        page.insert_text((50, 60), "Second page content")

    return build_pdf(tmp_path / "two-pages.pdf", [first, second])


@pytest.fixture
def four_page_pdf(tmp_path: Path) -> Path:
    def writer(page_number: int) -> PageWriter:
        def write(page: pymupdf.Page) -> None:
            page.insert_text((50, 60), f"Page {page_number} content")

        return write

    return build_pdf(
        tmp_path / "four-pages.pdf",
        [writer(number) for number in range(1, 5)],
    )


@pytest.fixture
def text_pdf(tmp_path: Path) -> Path:
    def writer(page: pymupdf.Page) -> None:
        page.insert_text((50, 60), "Hello page one")
        page.insert_text((50, 90), "second block")

    return build_pdf(tmp_path / "text.pdf", [writer])


@pytest.fixture
def empty_pdf(tmp_path: Path) -> Path:
    return build_pdf(tmp_path / "empty.pdf", page_count=1)


@pytest.fixture
def text_light_pdf(tmp_path: Path) -> Path:
    def writer(page: pymupdf.Page) -> None:
        page.insert_text((50, 60), "A")

    return build_pdf(tmp_path / "text-light.pdf", [writer])


@pytest.fixture
def asset_pdf(tmp_path: Path) -> Path:
    def writer(page: pymupdf.Page) -> None:
        pixmap = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, 6, 4), 0)
        pixmap.clear_with(180)
        page.insert_image(pymupdf.Rect(160, 100, 220, 140), pixmap=pixmap)
        page.draw_rect(
            pymupdf.Rect(40, 100, 140, 160),
            color=(1, 0, 0),
            fill=(0, 0, 1),
        )
        page.draw_line((40, 200), (140, 200), color=(0, 1, 0))

    return build_pdf(tmp_path / "assets.pdf", [writer])


@pytest.fixture
def broken_pdf(tmp_path: Path) -> Path:
    path = tmp_path / "broken.pdf"
    path.write_bytes(b"this is not a pdf")
    return path


@pytest.fixture
def png_file(tmp_path: Path) -> Path:
    pixmap = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, 2, 2), 0)
    pixmap.clear_with(0)
    path = tmp_path / "image.png"
    pixmap.save(str(path))
    return path
