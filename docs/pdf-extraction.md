# PDF page extraction

This document describes the single-page extraction module in
`src/study_agent/extraction/`. It covers the data contract, the public API,
extraction behavior, and dependency licensing considerations.

## Scope

Implemented:

- Opening a local PDF safely.
- Extracting one physical page by its 1-based page number.
- Raw page text.
- Text blocks with bounding boxes and basic layout metadata.
- Raster image metadata (no image files are written).
- Vector drawing metadata (no semantic interpretation).
- Stage-level extraction warnings.

Not implemented in this step:

- Full-book processing.
- Printed book page number inference.
- Text normalization, glyph repair, or OCR.
- Chunking, embeddings, vector storage, retrieval, or LLM integration.
- Saving extracted images or rendering figure crops.
- Understanding circuit diagrams or equations.

## Library and licensing

The extractor uses **PyMuPDF** (`import pymupdf`) and pins it as
`pymupdf>=2.2,<3.0.0`.

PyMuPDF is offered by Artifex under a dual license: **AGPL-3.0** or a
**commercial license**. This is a licensing consideration for the project, not
a legal determination. Before distributing or deploying this project, confirm
that the chosen usage and distribution model is compatible with the applicable
PyMuPDF license. In particular, AGPL-3.0 has source-availability implications
for network-accessible services. No legal conclusion is made here.

The dependency also installs PyMuPDF's own transitive packages, including
`pymupdf-layout`, `pymupdf4llm`, and `onnxruntime`. Review those licenses as
part of the same dependency review.

## Data contract

All models are immutable Pydantic models in `models.py`.

| Model | Purpose | Key fields |
|---|---|---|
| `ExtractedPage` | One physical PDF page | `source_filename`, `page_number`, `raw_text`, `text_blocks`, `raster_images`, `vector_drawings`, `warnings` |
| `TextBlock` | One text block | `text`, `bounding_box`, `block_number`, `line_count` |
| `RasterImageMetadata` | One image placement | `bounding_box`, `xref`, `width`, `height` |
| `VectorDrawingMetadata` | One vector path | `bounding_box`, `drawing_type`, `path_item_count` |
| `ExtractionWarning` | Non-fatal stage failure | `code`, `message` |
| `BoundingBox` | Shared coordinate rectangle | `x0`, `y0`, `x1`, `y1` |

Contract rules:

- `page_number` is the physical PDF page number, 1-based. It is not the printed
  book page number.
- `raw_text` is exactly what `page.get_text("text", sort=True)` returns.
- Text is not normalized or repaired. Known PDF glyph corruption and ligatures
  remain in the output.
- `warnings` is separate from extracted content. A failed extraction stage
  returns an empty result plus a warning rather than a partial, unmarked value.
- Vector drawing metadata describes raw paths only. A drawing is not a
  recognized circuit symbol.

## Public API

```python
from pathlib import Path

from study_agent.extraction import (
    PageNumberOutOfRangeError,
    PdfNotFoundError,
    PdfUnreadableError,
    extract_page,
    open_pdf,
)

page = extract_page(Path("data/raw/Circuit Design with VHDL.pdf"), 30)

print(page.source_filename)   # "Circuit Design with VHDL.pdf"
print(page.page_number)       # 30
print(len(page.raw_text))
print(len(page.text_blocks))
print([image.xref for image in page.raster_images])
print([drawing.drawing_type for drawing in page.vector_drawings])
print([warning.code for warning in page.warnings])
```

`open_pdf()` is available for lower-level inspection. The caller owns and must
close the returned document.

Errors:

| Exception | Condition |
|---|---|
| `PdfNotFoundError` | The path is missing or is not a regular file. |
| `PdfUnreadableError` | The file cannot be parsed, is not a PDF, or is password-protected. |
| `PageNumberOutOfRangeError` | The 1-based page number does not exist. |

All three inherit from `PdfExtractionError`.

Passing a non-integer `page_number` (including `bool`) raises `TypeError`
before the PDF is opened.

## Extraction behavior

- Raw text: `page.get_text("text", sort=True)`, the mode selected in the Phase
  02 benchmark.
- Text blocks: `page.get_text("blocks", sort=True)`, filtered to non-empty text
  blocks by `block_type == 0`.
- Raster images: `page.get_image_info(xrefs=True)`. Only metadata is collected.
  No image bytes are written to disk.
- Vector drawings: `page.get_drawings()`. Path type codes are mapped to
  `"fill"`, `"stroke"`, and `"fill+stroke"`. Item counts describe raw path
  construction, not symbol complexity.
- Coordinates are PDF points with a top-left origin, matching PyMuPDF.

If a stage raises, the page is still returned with that stage empty and an
`ExtractionWarning` whose `code` is one of:

- `text_extraction_failed`
- `text_blocks_failed`
- `raster_images_failed`
- `vector_drawings_failed`

## Testing

Tests build synthetic PDFs in `tmp_path`; they do not read the textbook and do
not use the network. Covered behavior includes:

- 1-based page numbering.
- Raw text extraction.
- Empty and text-light pages.
- Text block boxes and metadata.
- Raster image and vector drawing metadata.
- JSON model round-trip.
- Invalid page numbers.
- Missing, unreadable, and non-PDF files.
- Stage failure to warning conversion.
