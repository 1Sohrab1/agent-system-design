# Text cleaning and normalization

This document describes the cleaning layer in `src/study_agent/cleaning/`. It
covers the data contract, the deterministic transformations, repeated
header/footer handling, persistence, and the guarantees that keep raw
extraction data separate from cleaned text.

## Scope

Implemented:

- Cleaning already-extracted `ExtractedPage` records or an existing raw JSONL
  file.
- Normalizing line endings, trailing whitespace, excessive blank lines, and
  page-edge blank lines.
- Expanding unambiguous Latin ligatures.
- Normalizing Arabic Yeh/Kaf variants to Persian forms.
- Removing a repeated page footer only with strong cross-page evidence.
- Preserving and reporting suspicious characters instead of guessing their
  meaning.
- Writing cleaned records to a separate JSONL file under `data/processed/`.

Not implemented in this step:

- OCR, glyph repair, or inferred replacement of corrupted characters.
- Sentence rewriting, summarization, or any LLM-based cleaning.
- Chunking, embeddings, vector storage, retrieval, or RAG.
- Removing repeated headers, chapter titles, code, page references, or diagram
  labels.

Cleaning is a separate layer. It never modifies the source PDF or the raw
extraction JSONL.

## Data contract

All models are immutable Pydantic models in `models.py`.

| Model | Purpose | Key fields |
|---|---|---|
| `CleanedPage` | Cleaned text for one physical PDF page | `source_filename`, `page_number`, `source_raw_sha256`, `cleaned_text`, `extraction_warnings`, `cleaning_warnings`, `transformations` |
| `CleaningWarning` | A non-fatal issue found while cleaning one page | `code`, `message`, `line_number` |
| `AppliedTransformation` | One deterministic transformation and how often it applied | `name`, `occurrences` |
| `CleaningStatistics` | Aggregate counts for one run | `page_count`, `warning_count`, `pages_with_warnings`, `transformations` |

Contract rules:

- `page_number` is the physical PDF page number, 1-based, not the printed book
  page number. The input order is preserved.
- `source_raw_sha256` is the SHA-256 of the raw extracted text that the record
  was cleaned from. It identifies the source record without duplicating it.
- `extraction_warnings` is copied from the raw record unchanged.
- `cleaning_warnings` describes cleaning decisions only. It is separate from
  the cleaned text.
- `cleaned_text` contains the documented transformations and nothing else.
- Source filename, page number, and warnings are never dropped.

## Public API

```python
from pathlib import Path

from study_agent.cleaning import clean_jsonl, clean_pages, read_cleaned_pages

run = clean_jsonl(Path("data/processed/circuit-design-with-vhdl.pages.jsonl"))

print(run.output_path)
print(run.statistics.page_count)
print(run.statistics.warning_count)
print([page.page_number for page in run.pages])

records = read_cleaned_pages(run.output_path)
```

`clean_pages()` cleans an in-memory sequence of `ExtractedPage` records and
returns a tuple in the same order. `clean_page()` cleans a single record without
batch-level footer detection.

By default, the output path is:

```text
data/processed/<source-stem-slug>.cleaned.jsonl
```

For example, `Circuit Design with VHDL.pdf` becomes
`data/processed/circuit-design-with-vhdl.cleaned.jsonl`. The default path is
returned by `default_cleaned_output_path()` without writing anything.

Pass `output_path` and `output_dir` to override the destination. The resolved
output path must remain inside `output_dir`.

## Transformations

Transformations run in this order. Each is counted in `transformations` only
when it changes something.

| Name | Effect |
|---|---|
| `remove_repeated_footer` | Removes exact repeated trailing footer lines detected across the batch. |
| `normalize_line_endings` | Converts CRLF and bare CR to LF. |
| `strip_trailing_whitespace` | Removes ASCII spaces and tabs at the end of each line. Other whitespace and control characters are preserved for reporting. |
| `collapse_blank_lines` | Replaces runs of 3 or more newlines with 2 newlines, keeping one blank line between paragraphs. |
| `strip_page_edges` | Removes leading and trailing blank lines from the page. |
| `replace_ligatures` | Expands `ﬀ`, `ﬁ`, `ﬂ`, `ﬃ`, `ﬄ`, `ﬅ`, and `ﬆ` to their plain letter sequences. |
| `normalize_persian_characters` | Maps Arabic Yeh/Kaf and their presentation forms to Persian `ی`/`ک`. |

Internal spaces are not collapsed. Leading indentation, code layout, paragraph
breaks, punctuation, quotes, dashes, math symbols, digits, and VHDL identifiers
and operators are preserved. A page is never reduced to a single line.
Unusual whitespace characters such as non-breaking spaces, form feeds, and
vertical tabs are not treated as ordinary trailing spaces; they are preserved
and reported by the suspicious-character scan.

## Repeated headers and footers

Header/footer handling is deliberately conservative and uses only page-edge
lines across the batch. At least two pages are required for any cross-page
decision.

A footer is removed only when all of the following hold:

- the exact same line is the last non-empty line on every page in the batch;
- it is 4 to 80 characters long and contains no spaces;
- it is not all lowercase and contains at least one letter;
- it does not look like code or a number-prefixed code line;
- it is a known publication watermark.

Only known watermarks are eligible for automatic removal. Every other
single-token line is preserved as possible VHDL text, an identifier, an
all-uppercase technical token, a short technical label, a diagram label, or
meaningful content. This deliberately prefers false negatives over deleting
technical content.

A standalone page number, a multi-word line, a running header, a repeated
chapter title, a short technical line, and a code divider are preserved.
Warnings are emitted for repeated header candidates and for repeated footer
candidates that are detected but not removed. A footer repeated on only some
pages is preserved without a furniture warning because it is not an
all-page candidate.

Headers are never removed automatically. Running headers often contain a
chapter title, a printed page number, or both, so they are reported and kept.

## Suspicious characters

Some PDF fonts produce characters whose intended meaning is not knowable from
the text alone. The cleaner preserves these characters exactly and emits a
`suspicious_character` warning with the code point and occurrence count.

The scan covers:

- C0 control characters except newline and tab, including U+0002, U+000B,
  U+000C, and U+001C;
- DEL (U+007F) and C1 control characters such as U+0085;
- Unicode replacement characters;
- private-use characters;
- unusual Unicode whitespace separators such as U+00A0;
- the known font-encoding anomalies listed below.

The scan splits only on LF so that control characters which Python's
`str.splitlines()` treats as line boundaries are still detected. Ordinary LF
line endings and tabs continue to work normally.

Examples observed in the source PDF:

- `¼` (U+00BC) where a VHDL assignment operator was likely intended;
- `¤` (U+00A4) inside a word such as `bu¤er`;
- `‰` (U+2030) inside a word;
- control characters such as U+0002.

The cleaner never maps `¼` to `=`, never maps a control character to an
operator, and never repairs a word from context. Guessing is left to a later,
explicitly reviewed step. This is not a claim that every possible Unicode
control or format character is detected; the categories above define the
current guarantee.

## Errors

| Exception | Condition |
|---|---|
| `CleaningInputError` | A raw or cleaned JSONL file is missing, unreadable, invalid UTF-8, malformed, empty, or mixes source filenames. |
| `CleanedOutputExistsError` | The cleaned output already exists. |
| `CleanedOutputPathError` | The resolved output path is outside `output_dir`. |

All of these inherit from `CleaningError`.

An existing cleaned output is never overwritten, truncated, or replaced.
Records are written to a temporary file in the output directory, flushed and
closed, then published without replacing an existing destination. A failed
write removes the temporary file and leaves any existing output untouched.
Re-running the same input requires removing or renaming the previous output
first, which keeps every run reproducible and auditable.

## Determinism

Given the same raw records and the same batch, the cleaned output is
byte-for-byte identical across runs. There is no randomness, no timestamp, no
model call, and no network access. The raw JSONL and the source PDF are opened
read-only.

## Testing

Tests use synthetic `ExtractedPage` records and temporary files; they do not
read the textbook and do not use the network. Covered behavior includes:

- CRLF and bare-CR normalization.
- Trailing whitespace removal with preserved indentation.
- Preservation of non-breaking spaces, form feeds, vertical tabs, and other
  unusual whitespace.
- Blank-line collapsing and paragraph preservation.
- Page-edge trimming without losing leading indentation.
- Latin ligature expansion.
- Persian Yeh/Kaf and presentation-form normalization.
- Preservation of Latin text, VHDL, math symbols, digits, and typography.
- Preservation and warning of C0/C1 controls, DEL, replacement characters,
  private-use characters, unusual whitespace, and encoding anomalies.
- Exact repeated watermark removal.
- Header, chapter-title, code-divider, page-number, multi-word footer,
  uppercase technical token, number-prefixed code line, and short technical
  label false positives.
- Source metadata, raw-text fingerprint, and extraction-warning preservation.
- JSONL round-trip, deterministic output, atomic publication, temporary-file
  cleanup after write failure, and output protection.
- Invalid, missing, unreadable, invalid-UTF-8, empty, and mixed-source input.
- Empty cleaned JSONL rejection and invalid-UTF-8 cleaned JSONL rejection.
- Raw input file immutability.
Development and Validation
Before submitting changes to the text-cleaning module, run the project's quality checks from the repository root.
Install Dependencies
Synchronize the project dependencies, including development tools:
uv sync --all-groups
Run Quality Checks
Check the source code for linting issues:
uv run ruff check src tests
Verify code formatting:
uv run ruff format --check src tests
Run static type checking:
uv run mypy --strict src
Run the test suite:
uv run pytest -q
All checks should pass before submitting a pull request.
Contribution Guidelines
Keep changes focused and consistent with the existing architecture.
Add or update tests when modifying cleaning behavior.
Preserve the original extraction data and source PDF.
Do not commit generated data, temporary files, or environment secrets.
Document any changes that affect the cleaning pipeline or its public behavior.
