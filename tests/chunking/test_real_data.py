from __future__ import annotations

from collections import Counter
from pathlib import Path

import pytest

from study_agent.chunking import Chunk, ChunkingConfig, chunk_jsonl, read_chunks
from study_agent.chunking.structure import parse_pages
from study_agent.cleaning import read_cleaned_pages

_REPO_ROOT = Path(__file__).resolve().parents[2]
_CLEANED_PATH = _REPO_ROOT / "data" / "processed" / "circuit-design-with-vhdl.cleaned.jsonl"


def test_pages_30_to_39_chunking_validation(tmp_path: Path) -> None:
    if not _CLEANED_PATH.exists():
        pytest.skip("real cleaned JSONL is not present in this workspace")

    before = _CLEANED_PATH.read_bytes()
    pages = read_cleaned_pages(_CLEANED_PATH)
    assert [page.page_number for page in pages] == list(range(30, 40))

    first_output = tmp_path / "first.chunks.jsonl"
    second_output = tmp_path / "second.chunks.jsonl"
    first = chunk_jsonl(
        _CLEANED_PATH,
        output_path=first_output,
        output_dir=tmp_path,
    )
    chunk_jsonl(
        _CLEANED_PATH,
        output_path=second_output,
        output_dir=tmp_path,
    )

    assert _CLEANED_PATH.read_bytes() == before
    assert first_output.read_bytes() == second_output.read_bytes()
    chunks = read_chunks(first_output)
    assert chunks == first.chunks
    assert first.statistics.page_count == 10
    assert first.statistics.chunk_count == len(chunks)
    assert all(chunk.char_count <= ChunkingConfig().max_chars for chunk in chunks)

    document = parse_pages(pages)
    headers = {parsed.page.page_number: parsed.running_header for parsed in document.pages}
    assert headers[30] == "Code Structure 17"
    assert headers[31] == "18 Chapter 2"
    assert headers[32] == "Code Structure 19"
    assert headers[38] is None
    assert headers[39] == "26 Chapter 3"

    header_lines: set[tuple[int, int]] = set()
    for page in pages:
        if headers[page.page_number] is None:
            continue
        for line_number, line in enumerate(
            page.cleaned_text.split("\n"),
            start=1,
        ):
            if line.strip():
                header_lines.add((page.page_number, line_number))
                break

    counts = _source_line_counts(chunks)
    for page in pages:
        for line_number, line in enumerate(
            page.cleaned_text.split("\n"),
            start=1,
        ):
            key = (page.page_number, line_number)
            if line.strip() and key not in header_lines:
                assert counts[key] == 1, f"line {key} covered {counts[key]} times"
    for chunk in chunks:
        for source_page in chunk.source_pages:
            for line_number in range(
                source_page.line_start,
                source_page.line_end + 1,
            ):
                assert (
                    source_page.page_number,
                    line_number,
                ) not in header_lines

    assert any(
        chunk.page_start == 31
        and chunk.page_end == 32
        and "16       ELSIF (clk'EVENT AND clk='1') THEN\n17          q <= d;" in chunk.text
        for chunk in chunks
    )
    combined_text = "\n".join(chunk.text for chunk in chunks)
    assert "¼" in combined_text
    assert "‰" in combined_text
    assert "¤" in combined_text
    assert any(
        warning.code == "suspicious_character"
        for chunk in chunks
        for source_page in chunk.source_pages
        for warning in source_page.cleaning_warnings
    )


def _source_line_counts(chunks: tuple[Chunk, ...]) -> Counter[tuple[int, int]]:
    counts: Counter[tuple[int, int]] = Counter()
    for chunk in chunks:
        for source_page in chunk.source_pages:
            for line_number in range(
                source_page.line_start,
                source_page.line_end + 1,
            ):
                counts[(source_page.page_number, line_number)] += 1
    return counts
