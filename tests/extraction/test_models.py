from __future__ import annotations

import pytest
from pydantic import ValidationError

from study_agent.extraction.models import (
    BoundingBox,
    ExtractedPage,
    ExtractionWarning,
    RasterImageMetadata,
    TextBlock,
    VectorDrawingMetadata,
)


def _sample_page() -> ExtractedPage:
    return ExtractedPage(
        source_filename="sample.pdf",
        page_number=3,
        raw_text="raw text\n",
        text_blocks=(
            TextBlock(
                text="raw text\n",
                bounding_box=BoundingBox(x0=1.0, y0=2.0, x1=3.0, y1=4.0),
                block_number=0,
                line_count=1,
            ),
        ),
        raster_images=(
            RasterImageMetadata(
                bounding_box=BoundingBox(x0=10.0, y0=20.0, x1=30.0, y1=40.0),
                xref=7,
                width=4,
                height=3,
            ),
        ),
        vector_drawings=(
            VectorDrawingMetadata(
                bounding_box=BoundingBox(x0=5.0, y0=6.0, x1=7.0, y1=8.0),
                drawing_type="stroke",
                path_item_count=2,
            ),
        ),
        warnings=(ExtractionWarning(code="example", message="example warning"),),
    )


def test_extracted_page_round_trips_through_json() -> None:
    page = _sample_page()

    restored = ExtractedPage.model_validate_json(page.model_dump_json())

    assert restored == page


def test_extracted_page_rejects_non_positive_page_number() -> None:
    with pytest.raises(ValidationError):
        ExtractedPage(
            source_filename="sample.pdf",
            page_number=0,
            raw_text="",
            text_blocks=(),
            raster_images=(),
            vector_drawings=(),
            warnings=(),
        )


def test_bounding_box_can_be_built_from_sequence() -> None:
    box = BoundingBox.from_sequence((1, 2, 3, 4))

    assert box == BoundingBox(x0=1.0, y0=2.0, x1=3.0, y1=4.0)


@pytest.mark.parametrize(
    "coordinates",
    [
        pytest.param((10.0, 0.0, 5.0, 1.0), id="inverted-x"),
        pytest.param((0.0, 10.0, 1.0, 5.0), id="inverted-y"),
        pytest.param((float("nan"), 0.0, 1.0, 1.0), id="nan-x0"),
        pytest.param((0.0, float("nan"), 1.0, 1.0), id="nan-y0"),
        pytest.param((0.0, 0.0, float("nan"), 1.0), id="nan-x1"),
        pytest.param((0.0, 0.0, 1.0, float("nan")), id="nan-y1"),
        pytest.param((float("inf"), 0.0, 1.0, 1.0), id="positive-infinity"),
        pytest.param((0.0, 0.0, 1.0, float("-inf")), id="negative-infinity"),
    ],
)
def test_bounding_box_rejects_invalid_geometry(
    coordinates: tuple[float, float, float, float],
) -> None:
    with pytest.raises(ValidationError):
        BoundingBox.from_sequence(coordinates)


@pytest.mark.parametrize(
    "coordinates",
    [
        pytest.param((1.0, 2.0, 1.0, 2.0), id="point"),
        pytest.param((1.0, 2.0, 5.0, 2.0), id="zero-height"),
        pytest.param((1.0, 2.0, 1.0, 6.0), id="zero-width"),
    ],
)
def test_bounding_box_allows_zero_area(
    coordinates: tuple[float, float, float, float],
) -> None:
    box = BoundingBox.from_sequence(coordinates)

    assert box.x0 == coordinates[0]
    assert box.y0 == coordinates[1]
    assert box.x1 == coordinates[2]
    assert box.y1 == coordinates[3]


def test_optional_image_dimensions_default_to_none() -> None:
    image = RasterImageMetadata(
        bounding_box=BoundingBox(x0=0.0, y0=0.0, x1=1.0, y1=1.0),
        xref=1,
    )

    assert image.width is None
    assert image.height is None
