from __future__ import annotations

from pathlib import Path

import pytest

from study_agent.extraction.page import extract_page


def test_raster_image_metadata_is_collected(asset_pdf: Path) -> None:
    page = extract_page(asset_pdf, 1)

    assert len(page.raster_images) == 1
    image = page.raster_images[0]
    assert image.width == 6
    assert image.height == 4
    assert image.xref > 0
    assert image.bounding_box.x0 == pytest.approx(160.0)
    assert image.bounding_box.y0 == pytest.approx(100.0)
    assert image.bounding_box.x1 == pytest.approx(220.0)
    assert image.bounding_box.y1 == pytest.approx(140.0)


def test_vector_drawing_metadata_is_collected(asset_pdf: Path) -> None:
    page = extract_page(asset_pdf, 1)

    assert len(page.vector_drawings) == 2
    drawing_types = {drawing.drawing_type for drawing in page.vector_drawings}
    assert drawing_types == {"fill+stroke", "stroke"}
    for drawing in page.vector_drawings:
        assert drawing.path_item_count >= 1
        assert drawing.bounding_box.x0 <= drawing.bounding_box.x1
        assert drawing.bounding_box.y0 <= drawing.bounding_box.y1


def test_text_only_page_has_no_raster_or_vector_assets(text_pdf: Path) -> None:
    page = extract_page(text_pdf, 1)

    assert page.raster_images == ()
    assert page.vector_drawings == ()
