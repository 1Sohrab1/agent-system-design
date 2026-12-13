"""Raster image inspection without writing image files."""

from __future__ import annotations

from typing import Any, cast

import pymupdf

from study_agent.extraction.models import BoundingBox, RasterImageMetadata


def inspect_raster_images(page: pymupdf.Page) -> tuple[RasterImageMetadata, ...]:
    """Return metadata for every raster image placement on the page.

    Only metadata is collected. Image pixels are not extracted or saved.
    """

    raw_images = cast("list[dict[str, Any]]", page.get_image_info(xrefs=True))
    images: list[RasterImageMetadata] = []
    for raw_image in raw_images:
        bbox = raw_image.get("bbox")
        if bbox is None:
            continue
        images.append(
            RasterImageMetadata(
                bounding_box=BoundingBox.from_sequence(bbox),
                xref=int(raw_image.get("xref", 0)),
                width=_optional_dimension(raw_image.get("width")),
                height=_optional_dimension(raw_image.get("height")),
            )
        )
    return tuple(images)


def _optional_dimension(value: object) -> int | None:
    if value is None:
        return None
    return int(cast(int, value))
