# Text chunking

This document describes the chunking layer in `src/study_agent/chunking/`. It
explains the data contract, structural heuristics, packing and overlap rules,
provenance, persistence, and the limits of what the current implementation can
claim.

## Scope

Implemented:

- Chunking already-cleaned `CleanedPage` records or an existing cleaned JSONL
  file.
- Character-bounded chunks with a target size, a packing maximum, a soft
  minimum, and bounded prose overlap.
- Conservative detection of headings, prose, VHDL code, and layout-like text.
- Page-spanning chunks with exact per-page line and character provenance.
- Excluding detected running page headers from chunk text while recording them
  in metadata.
- Preserving extraction and cleaning warnings with page and line filtering.
- Deterministic SHA-256 chunk identities.
- Writing chunks to a separate JSONL file under `data/processed/`.

Not implemented in this step:

- Token-based or model-based chunking. No tokenizer is installed or configured.
- OCR, glyph repair, or reconstruction of corrupted PDF characters.
- Reliable Figure/Table classification from plain text. Layout detection is a
  conservative heuristic, not a semantic claim.
- Embeddings, vector storage, indexing, retrieval, RAG, or LLM calls.
- Resumable chunking. Boundaries depend on the complete ordered input, so a
  partial batch is not treated as a valid prefix.

Chunking reads cleaned text only. It never modifies the source PDF, the raw
extraction JSONL, or the cleaned JSONL.

## Data contract

All models are immutable Pydantic models in `models.py`.

| Model | Purpose | Key fields |
|---|---|---|
| `Chunk` | One deterministic chunk | `chunk_id`, `chunk_index`, `text`, `char_count`, `content_kind`, `heading_path`, `page_start`, `page_end`, `overlap_chars`, continuation flags, `source_pages`, `overlap_source_pages` |
| `ChunkSourcePage` | The non-overlap source span on one page | `page_number`, `source_raw_sha256`, `line_start`, `line_end`, `char_start`, `char_end`, `running_header`, filtered warnings |
| `ChunkingConfig` | Character limits and overlap policy | `target_chars`, `max_chars`, `min_chars`, `overlap_chars`, `include_running_headers` |
| `ChunkContentKind` | Conservative content label | `prose`, `code`, `layout`, `mixed` |
| `ChunkingWarning` | A non-fatal run-level issue | `code`, `message`, `page_number` |
| `ChunkingStatistics` | Aggregate counts for one run | page/chunk counts, size statistics, page-spanning count, warning count |

Defaults:

| Setting | Default | Meaning |
|---|---:|---|
| `target_chars` | 1200 | Preferred packing size. |
| `max_chars` | 1600 | Maximum packing target for prose and whole-line code splits. |
| `min_chars` | 400 | Soft packing preference, not a guarantee. |
| `overlap_chars` | 150 | Maximum duplicated prose text between adjacent chunks. |
| `include_running_headers` | `False` | Keep detected running headers in chunk text. |

Limits are Unicode character counts (`len(text)`), not token counts. The
configuration rejects `min_chars > target_chars`, `target_chars > max_chars`,
and `overlap_chars >= target_chars` with `ValueError`.

`min_chars` is only a soft preference. A semantic boundary always wins: a new
heading, a code block, a layout block, or a target-size boundary can produce a
chunk shorter than `min_chars`.

## Public API

```python
from pathlib import Path

from study_agent.chunking import chunk_jsonl, chunk_pages, read_chunks

run = chunk_jsonl(Path("data/processed/circuit-design-with-vhdl.cleaned.jsonl"))

print(run.output_path)
print(run.statistics.chunk_count)
print(run.statistics.max_chunk_chars)
print(run.warnings)

chunks = read_chunks(run.output_path)
```

- `chunk_pages(pages, config=...)` chunks an in-memory sequence of cleaned pages.
- `chunk_jsonl(input_path, output_path=..., output_dir=..., config=...)` reads
  cleaned JSONL, chunks it, and writes a separate chunks JSONL file.
- `read_chunks(path)` reads, validates, and returns chunk records.
- `write_chunks(chunks, output_path, output_dir=...)` writes chunks atomically.
- `default_chunks_output_path(pages, output_dir=...)` returns the predictable
  output path without writing.
- `summarize(chunks, page_count=..., warnings=...)` computes run statistics.

By default, the output path is:

```text
data/processed/<source-stem-slug>.chunks.jsonl
```

For example, `Circuit Design with VHDL.pdf` becomes
`data/processed/circuit-design-with-vhdl.chunks.jsonl`.

Input requirements:

- every record must share one `source_filename`;
- page numbers must be unique and strictly increasing;
- at least one page and at least one chunkable unit are required;
- empty cleaned pages are skipped and reported as run-level warnings.

## Structural parsing

Cleaned text is parsed into ordered structural units before any chunk is
packed. Units are separated by blank lines. Each unit keeps the exact cleaned
`PageLine` records it came from.

### Headings

A single-line block is treated as a heading when it matches one of:

- a section heading such as `2.4 ARCHITECTURE`;
- an example or problem heading such as `Example 2.1: ...` or
  `Problem 2.1: ...`;
- a chapter-style title followed by a matching section, such as the malformed
  `    Data Types3` followed by `3.1 ...`.

Heading text is whitespace-normalized for `heading_path`, but the original text
in the chunk is unchanged. A heading always starts a new chunk, except that
consecutive headings are packed together. This keeps a section heading and its
immediate example/problem heading attached when they fit.

### Code

VHDL code detection requires several signals. A single operator, a single
semicolon, or prose that merely mentions `<¼` is not enough. Signals include:

- a majority of number-prefixed listing lines (`1  ...`, `2  ...`);
- comment-only or divider-only blocks;
- multiple VHDL keywords such as `ENTITY`, `ARCHITECTURE`, `SIGNAL`, or `USE`,
  combined with short code-like lines and semicolons/operators;
- multiple semicolons plus an assignment/comparison operator and short lines;
- a single semicolon plus an operator only when every line is code-like.

Code units are preserved as units whenever possible. Oversized code is split
only at whole source lines, never inside a line. A single code line longer than
`max_chars` remains intact and may produce an oversized chunk.

Fill-in exercise lines with underscores, numbered gutters, comment separators,
and unusual PDF characters such as `<¼` are preserved exactly. Code lines are
never split, so a single code line longer than `max_chars` remains intact.

### Layout-like text

Figure and diagram text is fragmentary and may not appear in reading order.
The parser only marks a block as layout-like when there is conservative
evidence: a standalone `Figure ...` caption, or at least three short lines with
no sentence-ending punctuation. Short adjacent non-code blocks are expanded
into the same layout region.

This is not a Figure/Table classifier. A prose block that describes a figure
remains prose. Layout units are kept atomic; a very large layout unit may
exceed `max_chars` rather than being cut apart.

### Cross-page code continuation

Two code units are merged when they are on consecutive physical pages and:

- both have numbered listing lines, and the first number on the second page is
  the previous last number plus one; or
- neither unit has numbered lines.

The merged unit keeps every per-page line record. Prose is not force-merged
across an intervening figure or layout block.

## Packing, splitting, and overlap

Packing walks the ordered units and appends them to the current chunk until
adding the next unit would exceed `max_chars` or pass `target_chars` after the
soft minimum has been reached.

Rules:

- separators inside one split unit are a single newline; separators between
  units are a blank line;
- headings always start a new chunk unless the chunk contains only headings;
- oversized prose is split at a sentence boundary when one is available,
  otherwise at a line boundary;
- oversized code is split at whole line boundaries only;
- a source line is never split, even when it is longer than `max_chars`; the
  resulting chunk may be oversized so that line provenance stays exact;
- headings and layout units are atomic;
- a chunk never spans a gap in physical page numbers;
- prose overlap is added only when the next chunk starts with prose and the
  previous chunk ended with prose;
- overlap never copies code, heading, or layout text;
- overlap is limited to the trailing prose lines that fit within
  `overlap_chars`, is skipped when it would duplicate the entire previous
  chunk, and is not added if it would push the chunk over `max_chars`.

`continued_from_previous` and `continues_to_next` describe split-unit
continuation. A chunk that spans pages because a code listing continues across
a page boundary is not automatically marked as a split continuation; its
`page_start`/`page_end` and `source_pages` show the span.

## Provenance and warnings

`source_pages` describes the non-overlap body text in the chunk. It excludes:

- running header lines that were removed;
- text duplicated only as prose overlap.

`overlap_source_pages` describes the duplicated spans separately. This keeps
non-overlap source coverage exact: every non-header content line belongs to
exactly one chunk's `source_pages`.

For each source page, the chunk records:

- the 1-based physical page number;
- the source raw-text SHA-256 from the cleaned page;
- inclusive line bounds and character bounds in `cleaned_text`;
- the detected running header, when excluded;
- extraction warnings, unchanged from the source;
- cleaning warnings with no line number, or with a line number inside the
  covered span.

Chunk text may contain the source page's suspicious characters. The chunker
never repairs `¼`, `¤`, `‰`, control characters, or any other preserved PDF
anomaly.

## Running headers

The first non-empty line of a page is a running-header candidate only when it
matches a known shape, such as `Code Structure 17` or `18 Chapter 2`. A
candidate is excluded only when its digit-normalized template repeats on at
least two pages, or when the cleaner already emitted
`repeated_header_preserved` for that page.

The excluded header is stored in `ChunkSourcePage.running_header` and is not
part of chunk text. Set `include_running_headers=True` to keep it instead.

This is deliberately narrow. A legitimate first line that looks like a running
header can still be excluded when the same template repeats; the metadata makes
that decision auditable.

## Chunk identity

`chunk_id` is the full lowercase SHA-256 hex digest of a canonical JSON payload
containing:

- `chunking_version`;
- `source_filename`;
- `page_start` and `page_end`;
- the first source line number of the non-overlap span;
- the full chunk text, including any overlap text.

`chunk_index` is deliberately excluded, so identity does not depend on position
in the output file. `read_chunks()` recomputes and verifies the ID and rejects
duplicates, out-of-sequence indexes, and unsupported versions.

## Output and errors

| Exception | Condition |
|---|---|
| `ChunkingInputError` | Input cannot be read, is invalid, empty, malformed, or mixes source filenames; or no chunks can be produced. |
| `ChunksOutputExistsError` | The chunk output already exists. |
| `ChunksOutputPathError` | The resolved output path is outside `output_dir`. |

All inherit from `ChunkingError`. Invalid configuration raises `ValueError`.

Output is written to a temporary file in the output directory, flushed and
fsynced, then published without replacing an existing destination. A failed
write removes the temporary file. An existing chunk output is never
overwritten, truncated, or replaced.

## Determinism

Given the same cleaned records, order, configuration, and chunking version, the
output is byte-for-byte identical across runs. There is no randomness, no
timestamp, no model call, and no network access. The cleaned input is opened
read-only.

## Limitations

- Plain cleaned text has no font, geometry, or reading-order metadata.
  Headings, code, and layout are inferred from text shape only.
- Figure/Table content is not reliably identified. `layout` means “looks like
  fragmentary short text”, not “this is a figure”.
- Code detection prefers false negatives over splitting prose as code. A short
  code fragment with few signals may remain prose.
- Running-header detection depends on first-line shape and repetition. It does
  not understand chapter titles or printed page numbers.
- Headings, layout blocks, or any single source line longer than `max_chars`
  can produce a chunk larger than `max_chars`. Source lines are never split, so
  `max_chars` is a packing target for multi-line content, not an absolute size
  guarantee.
- Character limits are not token limits. Token-aware packing is deferred until
  a tokenizer is explicitly selected and configured.
- Chunking is not resumable. Rerunning requires the complete ordered cleaned
  input and a new output path.
- Overlap is applied only between adjacent prose blocks. Code, heading, and
  layout boundaries intentionally receive no overlap.

## Testing and validation

Synthetic tests cover configuration validation, immutable models, deterministic
IDs independent of `chunk_index`, heading paths, running-header exclusion,
code/prose/layout classification, cross-page code continuation, oversized prose
and code, prose overlap boundaries, warning filtering, exact non-overlap source
coverage, atomic publication, output protection, and malformed input.

A real-data test validates cleaned pages 30–39 when the cleaned JSONL is present
in the workspace. It checks:

- all ten pages are processed;
- running headers are excluded and recorded;
- every non-header content line is covered exactly once by non-overlap spans;
- the numbered code listing continues from page 31 to page 32 in one chunk;
- `¼`, `¤`, and `‰` are preserved;
- suspicious-character warnings survive into chunk metadata;
- reruns are byte-identical and the cleaned input is unchanged.

The real-data test writes to a temporary directory and never writes into
`data/processed/`.
