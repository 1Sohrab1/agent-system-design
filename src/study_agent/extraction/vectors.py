"""Vector drawing inspection without interpreting drawing semantics."""

from __future__ import annotations

from typing import Any, cast

import pymupdf

from study_agent.extraction.models import BoundingBox, VectorDrawingMetadata

_DRAWING_TYPES = {
    "f": "fill",
    "s": "stroke",
    "fs": "fill+stroke",
}


def inspect_vector_drawings(page: pymupdf.Page) -> tuple[VectorDrawingMetadata, ...]:
    """Return metadata for every vector drawing path on the page.

    The result describes raw path geometry only. It does not identify circuit
    symbols, connections, or any other semantic content.
    """

    raw_drawings = cast("list[dict[str, Any]]", page.get_drawings())
    drawings: list[VectorDrawingMetadata] = []
    for raw_drawing in raw_drawings:
        rect = raw_drawing.get("rect")
        if rect is None:
            continue
        raw_type = raw_drawing.get("type")
        raw_items = raw_drawing.get("items") or ()
        drawings.append(
            VectorDrawingMetadata(
                bounding_box=BoundingBox.from_sequence(rect),
                drawing_type=_drawing_type(raw_type),
                path_item_count=len(raw_items),
            )
        )
    return tuple(drawings)


def _drawing_type(value: object) -> str | None:
    if isinstance(value, str):
        return _DRAWING_TYPES.get(value)
    return None
