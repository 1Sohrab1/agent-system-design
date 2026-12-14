"""Deterministic packing of structural units into character-bounded chunks."""

from __future__ import annotations

import hashlib
import json
from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass, replace

from study_agent.chunking.models import (
    Chunk,
    ChunkContentKind,
    ChunkingConfig,
    ChunkSourcePage,
)
from study_agent.chunking.structure import (
    PageLine,
    ParsedDocument,
    StructureUnit,
    UnitKind,
)
from study_agent.cleaning.models import CleanedPage

CHUNKING_VERSION = "1"
_OVERLAP_SENTENCE_END = (".", "!", "?")


@dataclass(frozen=True)
class UnitPart:
    """A unit fragment that can be packed atomically."""

    unit_key: int
    kind: UnitKind
    text: str
    lines: tuple[PageLine, ...]
    heading_path: tuple[str, ...]
    continued_from_previous: bool
    continues_to_next: bool
    join_with_newline: bool


@dataclass(frozen=True)
class PackedItem:
    """One packed fragment, optionally marked as prose overlap."""

    part: UnitPart
    is_overlap: bool = False


def build_chunks(
    document: ParsedDocument,
    pages: Sequence[CleanedPage],
    config: ChunkingConfig,
) -> tuple[Chunk, ...]:
    """Pack structural units into chunks without changing source page text."""

    pages_by_number = {page.page_number: page for page in pages}
    if not pages_by_number:
        raise ValueError("pages must contain at least one page")
    source_filename = pages[0].source_filename
    running_headers = {parsed.page.page_number: parsed.running_header for parsed in document.pages}

    parts: list[UnitPart] = []
    for unit_key, unit in enumerate(document.units):
        parts.extend(_split_unit(unit, unit_key, config.max_chars))

    pending = deque(parts)
    current: list[PackedItem] = []
    current_length = 0
    last_items: tuple[PackedItem, ...] = ()
    chunks: list[Chunk] = []

    def flush() -> None:
        nonlocal current, current_length, last_items
        if not current:
            return
        chunks.append(
            _make_chunk(
                tuple(current),
                len(chunks),
                pages_by_number,
                running_headers,
                source_filename,
            )
        )
        last_items = tuple(current)
        current = []
        current_length = 0

    while pending:
        part = pending.popleft()

        if part.kind is UnitKind.HEADING and current and not _only_headings(current):
            flush()

        # Never merge content across non-consecutive physical pages.
        if current and part.lines[0].page_number > current[-1].part.lines[-1].page_number + 1:
            flush()
            pending.appendleft(part)
            continue

        if current:
            separator = _separator(current[-1].part, part)
            proposed = current_length + len(separator) + len(part.text)
            if proposed > config.max_chars:
                if _only_headings(current):
                    # A heading must not be emitted alone. Split prose to the
                    # remaining budget; attach atomic code/layout even if the
                    # resulting chunk exceeds max_chars.
                    budget = config.max_chars - current_length - len(separator)
                    if part.kind is UnitKind.PROSE and budget > 0:
                        head, tail = _split_part_to_budget(part, budget, prefer_sentence=True)
                        current.append(PackedItem(part=head))
                        flush()
                        if tail is not None:
                            pending.appendleft(tail)
                        continue
                    current.append(PackedItem(part=part))
                    flush()
                    continue
                # Flush and retry from an empty chunk. Oversized code/layout
                # units are kept whole and therefore may exceed max_chars.
                flush()
                pending.appendleft(part)
                continue
            if (
                proposed > config.target_chars
                and current_length >= config.min_chars
                and part.kind is not UnitKind.HEADING
            ):
                flush()
                pending.appendleft(part)
                continue

        if not current and last_items and part.kind is UnitKind.PROSE:
            overlap = _make_overlap(last_items, part, config)
            if overlap is not None:
                separator = _separator(overlap.part, part)
                if len(overlap.part.text) + len(separator) + len(part.text) <= config.max_chars:
                    current.append(overlap)
                    current_length = len(overlap.part.text)

        if current:
            current_length += len(_separator(current[-1].part, part))
        current.append(PackedItem(part=part))
        current_length += len(part.text)

    flush()
    return tuple(chunks)


def _split_unit(unit: StructureUnit, unit_key: int, max_chars: int) -> tuple[UnitPart, ...]:
    part = UnitPart(
        unit_key=unit_key,
        kind=unit.kind,
        text=unit.text,
        lines=unit.lines,
        heading_path=unit.heading_path,
        continued_from_previous=False,
        continues_to_next=False,
        join_with_newline=False,
    )
    if len(part.text) <= max_chars:
        return (part,)

    # Headings and layout units are atomic. Code and prose are split only at
    # whole source lines. A single line longer than max_chars is kept intact,
    # so exact line provenance is never ambiguous.
    if unit.kind in {UnitKind.HEADING, UnitKind.LAYOUT}:
        return (part,)

    parts: list[UnitPart] = []
    remaining = part
    while len(remaining.text) > max_chars:
        head, tail = _split_part_to_budget(
            remaining,
            max_chars,
            prefer_sentence=unit.kind is UnitKind.PROSE,
        )
        parts.append(head)
        if tail is None:
            break
        remaining = tail
    else:
        parts.append(remaining)
    return tuple(parts)


def _split_part_to_budget(
    part: UnitPart,
    budget: int,
    *,
    prefer_sentence: bool,
) -> tuple[UnitPart, UnitPart | None]:
    """Split a part at a source line boundary.

    A line that is itself longer than the budget is kept intact. This trades a
    possible oversized chunk for exact, unambiguous line provenance.
    """

    budget = max(budget, 1)
    if len(part.text) <= budget:
        return part, None

    text_lines = part.text.split("\n")
    if len(text_lines) != len(part.lines):
        raise ValueError("unit text and line provenance are not aligned")

    head_count = 0
    head_length = 0
    for index, text_line in enumerate(text_lines):
        added = len(text_line) + (1 if head_count else 0)
        if head_count == 0:
            if len(text_line) > budget:
                return part, None
            head_count = 1
            head_length = len(text_line)
            continue
        if head_length + added > budget:
            break
        head_count = index + 1
        head_length += added

    if prefer_sentence:
        head_count = _prefer_sentence_boundary(text_lines, head_count)
    head = replace(
        part,
        text="\n".join(text_lines[:head_count]),
        lines=part.lines[:head_count],
        continues_to_next=True,
    )
    tail = replace(
        part,
        text="\n".join(text_lines[head_count:]),
        lines=part.lines[head_count:],
        continued_from_previous=True,
        join_with_newline=True,
    )
    return head, tail


def _prefer_sentence_boundary(text_lines: Sequence[str], head_count: int) -> int:
    """Move a line-budget split back to a sentence end when one is reasonable."""

    if head_count <= 1:
        return head_count
    minimum = max(1, head_count // 2)
    for index in range(head_count - 1, minimum - 1, -1):
        if text_lines[index].rstrip().endswith(_OVERLAP_SENTENCE_END):
            return index + 1
    return head_count


def _separator(previous: UnitPart, current: UnitPart) -> str:
    if previous.unit_key == current.unit_key and current.join_with_newline:
        return "\n"
    return "\n\n"


def _only_headings(items: Sequence[PackedItem]) -> bool:
    return all(item.part.kind is UnitKind.HEADING for item in items)


def _make_overlap(
    last_items: Sequence[PackedItem],
    next_part: UnitPart,
    config: ChunkingConfig,
) -> PackedItem | None:
    if config.overlap_chars == 0 or not last_items:
        return None
    if next_part.kind is not UnitKind.PROSE:
        return None
    last = last_items[-1].part
    if last.kind is not UnitKind.PROSE:
        return None

    text_lines = last.text.split("\n")
    if len(text_lines) != len(last.lines):
        return None

    selected_lines: list[PageLine] = []
    selected_text: list[str] = []
    total = 0
    for line, text_line in zip(reversed(last.lines), reversed(text_lines), strict=True):
        added = len(text_line) + (1 if selected_lines else 0)
        if total + added > config.overlap_chars:
            break
        selected_lines.append(line)
        selected_text.append(text_line)
        total += added

    if not selected_lines:
        return None

    selected_lines.reverse()
    selected_text.reverse()
    start = len(last.lines) - len(selected_lines)
    while start > 0 and not last.lines[start - 1].text.rstrip().endswith(_OVERLAP_SENTENCE_END):
        previous = last.lines[start - 1]
        added = len(previous.text) + 1
        if total + added > config.overlap_chars:
            return None
        selected_lines.insert(0, previous)
        selected_text.insert(0, previous.text)
        total += added
        start -= 1

    # Do not duplicate an entire previous chunk as overlap.
    body_line_count = sum(len(item.part.lines) for item in last_items if not item.is_overlap)
    if len(selected_lines) == body_line_count:
        return None

    overlap_text = "\n".join(selected_text)
    if not overlap_text:
        return None
    return PackedItem(
        part=UnitPart(
            unit_key=next_part.unit_key,
            kind=UnitKind.PROSE,
            text=overlap_text,
            lines=tuple(selected_lines),
            heading_path=last.heading_path,
            continued_from_previous=False,
            continues_to_next=False,
            join_with_newline=next_part.join_with_newline,
        ),
        is_overlap=True,
    )


def _make_chunk(
    items: tuple[PackedItem, ...],
    chunk_index: int,
    pages_by_number: dict[int, CleanedPage],
    running_headers: dict[int, str | None],
    source_filename: str,
) -> Chunk:
    text_parts: list[str] = []
    for index, item in enumerate(items):
        if index:
            text_parts.append(_separator(items[index - 1].part, item.part))
        text_parts.append(item.part.text)
    text = "".join(text_parts)

    body_lines = tuple(line for item in items if not item.is_overlap for line in item.part.lines)
    source_pages = _source_pages(body_lines, pages_by_number, running_headers)
    overlap_lines = tuple(line for item in items if item.is_overlap for line in item.part.lines)
    overlap_source_pages = (
        _source_pages(overlap_lines, pages_by_number, running_headers) if overlap_lines else ()
    )
    kinds = [
        item.part.kind
        for item in items
        if not item.is_overlap and item.part.kind is not UnitKind.HEADING
    ]
    content_kind = _content_kind(kinds)

    heading_path: tuple[str, ...] = ()
    for item in reversed(items):
        if not item.is_overlap and item.part.heading_path:
            heading_path = item.part.heading_path
            break
    if not heading_path and items:
        heading_path = items[-1].part.heading_path

    overlap_chars = sum(len(item.part.text) for item in items if item.is_overlap)
    continued_from_previous = next(
        (item.part.continued_from_previous for item in items if not item.is_overlap),
        False,
    )
    continues_to_next = items[-1].part.continues_to_next
    page_start = source_pages[0].page_number
    page_end = source_pages[-1].page_number
    chunk_id = make_chunk_id(
        source_filename=source_filename,
        page_start=page_start,
        page_end=page_end,
        first_line_start=source_pages[0].line_start,
        text=text,
    )

    return Chunk(
        chunk_id=chunk_id,
        chunk_index=chunk_index,
        chunking_version=CHUNKING_VERSION,
        source_filename=source_filename,
        page_start=page_start,
        page_end=page_end,
        text=text,
        char_count=len(text),
        content_kind=content_kind,
        heading_path=heading_path,
        overlap_chars=overlap_chars,
        continued_from_previous=continued_from_previous,
        continues_to_next=continues_to_next,
        source_pages=source_pages,
        overlap_source_pages=overlap_source_pages,
    )


def _source_pages(
    lines: Sequence[PageLine],
    pages_by_number: dict[int, CleanedPage],
    running_headers: dict[int, str | None],
) -> tuple[ChunkSourcePage, ...]:
    if not lines:
        return ()
    grouped: dict[int, list[PageLine]] = {}
    for line in lines:
        grouped.setdefault(line.page_number, []).append(line)

    entries: list[ChunkSourcePage] = []
    for page_number in sorted(grouped):
        page = pages_by_number[page_number]
        page_lines = grouped[page_number]
        line_start = min(line.line_number for line in page_lines)
        line_end = max(line.line_number for line in page_lines)
        char_start = min(line.char_start for line in page_lines)
        char_end = max(line.char_end for line in page_lines)
        cleaning_warnings = tuple(
            warning
            for warning in page.cleaning_warnings
            if warning.line_number is None or line_start <= warning.line_number <= line_end
        )
        entries.append(
            ChunkSourcePage(
                page_number=page_number,
                source_raw_sha256=page.source_raw_sha256,
                line_start=line_start,
                line_end=line_end,
                char_start=char_start,
                char_end=char_end,
                running_header=running_headers.get(page_number),
                extraction_warnings=page.extraction_warnings,
                cleaning_warnings=cleaning_warnings,
            )
        )
    return tuple(entries)


def _content_kind(kinds: Sequence[UnitKind]) -> ChunkContentKind:
    unique = set(kinds)
    if not unique or unique == {UnitKind.PROSE}:
        return ChunkContentKind.PROSE
    if unique == {UnitKind.CODE}:
        return ChunkContentKind.CODE
    if unique == {UnitKind.LAYOUT}:
        return ChunkContentKind.LAYOUT
    return ChunkContentKind.MIXED


def make_chunk_id(
    *,
    source_filename: str,
    page_start: int,
    page_end: int,
    first_line_start: int,
    text: str,
    chunking_version: str = CHUNKING_VERSION,
) -> str:
    """Return a deterministic chunk identity independent of chunk_index."""

    payload = json.dumps(
        {
            "chunking_version": chunking_version,
            "source_filename": source_filename,
            "page_start": page_start,
            "page_end": page_end,
            "line_start": first_line_start,
            "text": text,
        },
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":"),
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()
