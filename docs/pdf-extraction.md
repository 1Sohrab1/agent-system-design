# PDF page extraction

This document describes the extraction module in
`src/study_agent/extraction/`. It covers the data contract, the public API,
single-page and controlled multi-page behavior, persistence, and dependency
licensing considerations.

## Scope

Implemented:

- Opening a local PDF safely.
- Extracting one physical page by its 1-based page number.
- Extracting a controlled multi-page selection: an inclusive range or an
  explicit ordered list.
- Persisting successful pages to JSON Lines (JSONL) under `data/processed/`.
- Recording page-level failures in a sidecar JSONL file.
- Resuming a multi-page run without duplicating completed pages.
- Raw page text.
- Text blocks with bounding boxes and basic layout metadata.
- Raster image metadata (no image files are written).
- Vector drawing metadata (no semantic interpretation).
- Stage-level extraction warnings.

Not implemented in this step:

- Automatic full-book discovery or printed book page number inference.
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
| `PageExtractionFailure` | A page that failed during a multi-page run | `source_filename`, `page_number`, `error_type`, `message` |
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

## Multi-page extraction

`extract_pages()` reuses `extract_page()` for each requested page, then streams
the records to JSONL. Page numbers are always 1-based physical PDF pages and
are processed in the order requested.

```python
from pathlib import Path

from study_agent.extraction import extract_pages, page_range, read_extracted_pages

pdf = Path("data/raw/Circuit Design with VHDL.pdf")

# Inclusive continuous range: pages 30 through 39.
result = extract_pages(pdf, page_range(30, 39))

# Explicit ordered list: pages 3, 1, and 2.
# result = extract_pages(pdf, [3, 1, 2])

print(result.output_path)        # <project>/data/processed/circuit-design-with-vhdl.pages.jsonl
print(result.failures_path)      # ...pages.failures.jsonl
print([page.page_number for page in result.extracted_pages])
print([failure.page_number for failure in result.failures])
print(result.skipped_pages)      # already completed pages during a resume

records = read_extracted_pages(result.output_path)
```

### Selection validation

`page_range(start, end)` is inclusive and rejects zero, negative, reversed, and
non-integer bounds. `validate_page_numbers(iterable)` rejects:

- empty selections;
- non-integer values, including `bool`;
- zero or negative page numbers;
- duplicate page numbers.

Duplicate page numbers are rejected rather than silently deduplicated or
reordered. `extract_pages()` also rejects a page number larger than the PDF's
page count before writing any output.

### Output format and location

By default, output is written to:

```text
data/processed/<source-stem-slug>.pages.jsonl
```

For example, `Circuit Design with VHDL.pdf` becomes
`data/processed/circuit-design-with-vhdl.pages.jsonl`. Pass `output_path` and
`output_dir` to override it; the resolved output path must remain inside
`output_dir`. `default_output_path()` returns the predictable default without
writing anything.

Each line of the successful-pages file is one `ExtractedPage` serialized with
`model_dump_json()`. A record preserves:

- source PDF filename;
- physical page number;
- raw extracted text;
- text block metadata;
- raster image metadata;
- vector drawing metadata;
- extraction warnings.

The source PDF is never copied, modified, or embedded. Generated files under
`data/processed/` are ignored by Git.

### Failures and resumption

A page that raises a `PdfExtractionError` is recorded in the append-only
failures sidecar:

```text
data/processed/<source-stem-slug>.pages.failures.jsonl
```

Each line is a `PageExtractionFailure`. The run continues with the remaining
pages, and each successful record is flushed immediately, so earlier successes
survive a later failure or interruption. Stage-level problems inside a page are
still represented as `ExtractionWarning` entries on that successful record.

If the output file already exists, `extract_pages()` raises
`OutputExistsError` unless `resume=True`. With `resume=True`, it reads the
existing page numbers, skips them, and appends only missing pages:

```python
result = extract_pages(pdf, page_range(30, 39), resume=True)
```

Existing records are never rewritten or duplicated. Because the failures
sidecar is append-only, it can contain historical failures for pages that later
succeeded; use the successful-pages file as the source of completed work.

Errors:

| Exception | Condition |
|---|---|
| `PdfNotFoundError` | The path is missing or is not a regular file. |
| `PdfUnreadableError` | The file cannot be parsed, is not a PDF, or is password-protected. |
| `PageNumberOutOfRangeError` | The 1-based page number does not exist. |
| `OutputExistsError` | The output file exists and `resume` was not requested. |
| `OutputPathError` | The resolved output path is outside `output_dir`. |
| `OutputFormatError` | An existing output cannot be read or contains invalid/duplicate records. |

All of these inherit from `PdfExtractionError`.

Passing a non-integer `page_number` (including `bool`) raises `TypeError`
before the PDF is opened. Invalid multi-page selections raise `TypeError` or
`ValueError` before any output is written.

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
- Inclusive page ranges and explicit ordered page lists.
- Selection validation, including booleans, duplicates, and out-of-range pages.
- JSONL serialization and metadata preservation.
- Per-page failure isolation and the failures sidecar.
- Resume behavior without duplicate records.
- Existing-output and output-path protection.
- Empty selections and corrupt existing output.
