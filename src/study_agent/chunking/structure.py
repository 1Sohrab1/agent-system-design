"""Deterministic structural parsing of cleaned page text.

This module does not split text into final chunks. It identifies conservative
structural units, detects repeated running page headers, and preserves exact
page/line provenance for every unit.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum

from study_agent.chunking.models import ChunkingWarning
from study_agent.cleaning.models import CleanedPage


class UnitKind(StrEnum):
    """Structural classification before chunk packing."""

    HEADING = "heading"
    PROSE = "prose"
    CODE = "code"
    LAYOUT = "layout"


@dataclass(frozen=True)
class PageLine:
    """One line of cleaned page text with exact page and character provenance."""

    page_number: int
    line_number: int
    char_start: int
    char_end: int
    text: str


@dataclass(frozen=True)
class StructureUnit:
    """One ordered structural unit of the document."""

    kind: UnitKind
    text: str
    lines: tuple[PageLine, ...]
    heading_path: tuple[str, ...]
    heading_text: str | None = None

    @property
    def page_start(self) -> int:
        return self.lines[0].page_number

    @property
    def page_end(self) -> int:
        return self.lines[-1].page_number


@dataclass(frozen=True)
class ParsedPage:
    """Structural parse result for one cleaned page."""

    page: CleanedPage
    running_header: str | None
    units: tuple[StructureUnit, ...]


@dataclass(frozen=True)
class ParsedDocument:
    """Ordered structural units and page-level inventory for one chunking run."""

    pages: tuple[ParsedPage, ...]
    units: tuple[StructureUnit, ...]
    warnings: tuple[ChunkingWarning, ...]
    skipped_empty_pages: tuple[int, ...]


_SECTION_HEADING_RE = re.compile(r"^(?P<chapter>\d+)\.(?P<section>\d+(?:\.\d+)*)\s+\S")
_EXAMPLE_HEADING_RE = re.compile(
    r"^(?:Example|Problem)\s+\d+(?:\.\d+)*\s*:\s+\S",
    re.IGNORECASE,
)
_CHAPTER_HEADING_RE = re.compile(
    r"^(?P<title>[A-Z][A-Za-z]*(?:\s+[A-Za-z]+){0,6})\s*(?P<number>\d{1,2})$"
)
_FIGURE_CAPTION_RE = re.compile(
    r"^Figure\s+(?:[A-Z]?\d+(?:\.\d+)?|P\d+(?:\.\d+)?)\s*$",
    re.IGNORECASE,
)
_NUMBERED_LINE_RE = re.compile(r"^\s*(?P<number>\d{1,3})\s{2,}\S")
_COMMENT_LINE_RE = re.compile(r"^\s*--")
_DIVIDER_LINE_RE = re.compile(r"^\s*-{3,}\s*$")
_VHDL_START_RE = re.compile(
    r"^\s*(?:LIBRARY|USE|ENTITY|ARCHITECTURE|BEGIN|END|PROCESS|PORT|SIGNAL|"
    r"CONSTANT|VARIABLE|IF|THEN|ELSIF|ELSE|FOR|WHILE|CASE|WHEN|LOOP|GENERATE|"
    r"COMPONENT|FUNCTION|PROCEDURE|PACKAGE|TYPE|SUBTYPE|ATTRIBUTE|BLOCK|WITH|"
    r"SELECT)\b",
    re.IGNORECASE,
)
# Semicolons are counted separately. A lone operator or a lone semicolon must
# never be enough to classify prose as VHDL.
_CODE_OPERATOR_RE = re.compile(r"(?:<=|<¼|:=|=>)")
_SENTENCE_END = (".", "!", "?")

_HEADER_PATTERNS = (
    re.compile(r"^\d{1,4}\s+Chapter\s+\d{1,4}$", re.IGNORECASE),
    re.compile(r"^[A-Za-z][A-Za-z &'.,-]{1,60}\s+\d{1,4}$"),
)


def parse_pages(
    pages: Sequence[CleanedPage],
    *,
    include_running_headers: bool = False,
) -> ParsedDocument:
    """Parse cleaned pages into ordered structural units.

    Running headers are excluded only when the candidate line matches a known
    running-header shape and is either repeated across pages or accompanied by
    the cleaner's ``repeated_header_preserved`` warning.
    """

    page_lines = {page.page_number: _page_lines(page) for page in pages}
    first_nonempty = {
        page.page_number: _first_nonempty(page_lines[page.page_number]) for page in pages
    }

    candidate_templates = Counter(
        _header_template(line.text)
        for line in first_nonempty.values()
        if line is not None and _is_header_candidate(line.text)
    )
    header_lines: dict[int, PageLine] = {}
    for page in pages:
        line = first_nonempty[page.page_number]
        if line is None or not _is_header_candidate(line.text):
            continue
        template = _header_template(line.text)
        if candidate_templates[template] >= 2 or _has_header_warning(page):
            header_lines[page.page_number] = line

    warnings: list[ChunkingWarning] = []
    skipped_empty_pages: list[int] = []
    parsed_pages: list[ParsedPage] = []
    units: list[StructureUnit] = []

    chapter_title: str | None = None
    current_chapter: str | None = None
    section_heading: str | None = None
    example_heading: str | None = None

    for page in pages:
        lines = page_lines[page.page_number]
        if not page.cleaned_text.strip():
            skipped_empty_pages.append(page.page_number)
            warnings.append(
                ChunkingWarning(
                    code="empty_page_skipped",
                    message=f"Page {page.page_number} has no cleaned text and was skipped.",
                    page_number=page.page_number,
                )
            )
            parsed_pages.append(ParsedPage(page=page, running_header=None, units=()))
            continue

        header = header_lines.get(page.page_number)
        if header is not None and not include_running_headers:
            content_lines = tuple(line for line in lines if line.line_number != header.line_number)
            running_header = " ".join(header.text.split())
        else:
            content_lines = lines
            running_header = None

        blocks = _split_blocks(content_lines)
        if not blocks:
            skipped_empty_pages.append(page.page_number)
            warnings.append(
                ChunkingWarning(
                    code="page_has_no_content_after_header",
                    message=(
                        f"Page {page.page_number} has no content after header detection "
                        "and was skipped."
                    ),
                    page_number=page.page_number,
                )
            )
            parsed_pages.append(ParsedPage(page=page, running_header=running_header, units=()))
            continue

        block_texts = tuple(_block_text(block) for block in blocks)
        kinds = _classify_blocks(block_texts)
        page_units: list[StructureUnit] = []

        for block, block_text, kind in zip(blocks, block_texts, kinds, strict=True):
            normalized = " ".join(block_text.split())

            if kind is UnitKind.HEADING:
                section = _section_heading_parts(normalized)
                if section is not None:
                    section_chapter = section[0]
                    if current_chapter is not None and section_chapter != current_chapter:
                        chapter_title = None
                    current_chapter = section_chapter
                    section_heading = normalized
                    example_heading = None
                elif _EXAMPLE_HEADING_RE.match(normalized):
                    example_heading = normalized
                else:
                    chapter_number = _chapter_heading_number(normalized)
                    if chapter_number is not None:
                        chapter_title = normalized
                        current_chapter = chapter_number
                        section_heading = None
                        example_heading = None

            path = tuple(
                heading
                for heading in (chapter_title, section_heading, example_heading)
                if heading is not None
            )
            page_units.append(
                StructureUnit(
                    kind=kind,
                    text=block_text,
                    lines=block,
                    heading_path=path,
                    heading_text=normalized if kind is UnitKind.HEADING else None,
                )
            )

        units.extend(page_units)
        parsed_pages.append(
            ParsedPage(page=page, running_header=running_header, units=tuple(page_units))
        )

    merged_units = _merge_code_continuations(tuple(units))
    return ParsedDocument(
        pages=tuple(parsed_pages),
        units=merged_units,
        warnings=tuple(warnings),
        skipped_empty_pages=tuple(skipped_empty_pages),
    )


def _page_lines(page: CleanedPage) -> tuple[PageLine, ...]:
    lines: list[PageLine] = []
    offset = 0
    for line_number, text in enumerate(page.cleaned_text.split("\n"), start=1):
        lines.append(
            PageLine(
                page_number=page.page_number,
                line_number=line_number,
                char_start=offset,
                char_end=offset + len(text),
                text=text,
            )
        )
        offset += len(text) + 1
    return tuple(lines)


def _first_nonempty(lines: Sequence[PageLine]) -> PageLine | None:
    for line in lines:
        if line.text.strip():
            return line
    return None


def _is_header_candidate(text: str) -> bool:
    normalized = " ".join(text.split())
    return any(pattern.match(normalized) for pattern in _HEADER_PATTERNS)


def _header_template(text: str) -> str:
    return re.sub(r"\d+", "#", " ".join(text.split()))


def _has_header_warning(page: CleanedPage) -> bool:
    return any(warning.code == "repeated_header_preserved" for warning in page.cleaning_warnings)


def _split_blocks(lines: Sequence[PageLine]) -> tuple[tuple[PageLine, ...], ...]:
    blocks: list[tuple[PageLine, ...]] = []
    current: list[PageLine] = []
    for line in lines:
        if line.text.strip():
            current.append(line)
        elif current:
            blocks.append(tuple(current))
            current = []
    if current:
        blocks.append(tuple(current))
    return tuple(blocks)


def _block_text(block: Sequence[PageLine]) -> str:
    return "\n".join(line.text for line in block)


def _classify_blocks(block_texts: Sequence[str]) -> tuple[UnitKind, ...]:
    kinds: list[UnitKind] = []
    for index, block_text in enumerate(block_texts):
        lines = block_text.split("\n")
        normalized = " ".join(block_text.split())
        if (
            len(lines) == 1
            and (_SECTION_HEADING_RE.match(normalized) or _EXAMPLE_HEADING_RE.match(normalized))
        ) or (index == 0 and _is_chapter_heading(normalized, block_texts[1:])):
            kinds.append(UnitKind.HEADING)
        elif _is_code_block(lines):
            kinds.append(UnitKind.CODE)
        elif _is_layout_block(lines):
            kinds.append(UnitKind.LAYOUT)
        else:
            kinds.append(UnitKind.PROSE)

    _expand_layout_neighbours(block_texts, kinds)
    return tuple(kinds)


def _section_heading_parts(text: str) -> tuple[str, str] | None:
    match = _SECTION_HEADING_RE.match(text)
    if match is None:
        return None
    return match.group("chapter"), match.group("section")


def _chapter_heading_number(text: str) -> str | None:
    match = _CHAPTER_HEADING_RE.match(text)
    if match is None:
        return None
    title = match.group("title")
    if title.lower() in {"figure", "table", "example", "problem", "chapter"}:
        return None
    return match.group("number")


def _is_chapter_heading(text: str, following: Sequence[str]) -> bool:
    number = _chapter_heading_number(text)
    if number is None:
        return False
    for candidate in following:
        section = _section_heading_parts(" ".join(candidate.split()))
        if section is not None and section[0] == number:
            return True
    return False


def _is_code_block(lines: Sequence[str]) -> bool:
    nonempty = [line.strip() for line in lines if line.strip()]
    if not nonempty:
        return False

    numbered = [line for line in nonempty if _NUMBERED_LINE_RE.match(line)]
    if len(numbered) >= 2 and len(numbered) * 2 >= len(nonempty):
        return True

    if all(_is_comment_or_divider(line) for line in nonempty):
        return True

    starts = sum(1 for line in nonempty if _VHDL_START_RE.match(line))
    semicolons = sum(line.count(";") for line in nonempty)
    operators = sum(1 for line in nonempty if _CODE_OPERATOR_RE.search(line))
    average_length = sum(len(line) for line in nonempty) / len(nonempty)
    short = average_length <= 70

    if starts >= 2 and semicolons + operators >= 1 and short:
        return True
    if starts >= 1 and semicolons >= 1 and short and len(nonempty) <= 4:
        return True
    if semicolons >= 2 and operators >= 1 and short:
        return True
    return bool(
        semicolons >= 1
        and operators >= 1
        and short
        and all(_is_code_like_line(line) for line in nonempty)
    )


def _is_comment_or_divider(line: str) -> bool:
    return bool(_COMMENT_LINE_RE.match(line) or _DIVIDER_LINE_RE.match(line))


def _is_code_like_line(line: str) -> bool:
    if _is_comment_or_divider(line):
        return True
    if _VHDL_START_RE.match(line):
        return True
    if ";" in line and _CODE_OPERATOR_RE.search(line):
        return True
    return line.endswith(";") and not line.endswith(".")


def _is_layout_block(lines: Sequence[str]) -> bool:
    nonempty = [line.strip() for line in lines if line.strip()]
    if not nonempty:
        return False
    if any(_FIGURE_CAPTION_RE.match(line) for line in nonempty):
        return True
    if len(nonempty) < 3:
        return False
    average_length = sum(len(line) for line in nonempty) / len(nonempty)
    if average_length > 50:
        return False
    return not any(line.endswith(_SENTENCE_END) for line in nonempty)


def _expand_layout_neighbours(block_texts: Sequence[str], kinds: list[UnitKind]) -> None:
    changed = True
    while changed:
        changed = False
        for index, kind in enumerate(kinds):
            if kind is not UnitKind.LAYOUT:
                continue
            for neighbour in (index - 1, index + 1):
                if not 0 <= neighbour < len(kinds):
                    continue
                if kinds[neighbour] in {UnitKind.HEADING, UnitKind.CODE, UnitKind.LAYOUT}:
                    continue
                if _is_short_layout_candidate(block_texts[neighbour].split("\n")):
                    kinds[neighbour] = UnitKind.LAYOUT
                    changed = True


def _is_short_layout_candidate(lines: Sequence[str]) -> bool:
    nonempty = [line.strip() for line in lines if line.strip()]
    if not nonempty or any(len(line) > 40 for line in nonempty):
        return False
    if any(line.endswith((".", "?", "!", ":")) for line in nonempty):
        return False
    return not _is_code_block(lines)


def _merge_code_continuations(units: tuple[StructureUnit, ...]) -> tuple[StructureUnit, ...]:
    merged: list[StructureUnit] = []
    for unit in units:
        if (
            merged
            and merged[-1].kind is UnitKind.CODE
            and unit.kind is UnitKind.CODE
            and merged[-1].page_end + 1 == unit.page_start
            and _code_continues(merged[-1], unit)
        ):
            previous = merged[-1]
            merged[-1] = StructureUnit(
                kind=UnitKind.CODE,
                text=f"{previous.text}\n{unit.text}",
                lines=previous.lines + unit.lines,
                heading_path=previous.heading_path,
            )
        else:
            merged.append(unit)
    return tuple(merged)


def _code_continues(previous: StructureUnit, current: StructureUnit) -> bool:
    previous_numbers = _numbered_lines(previous)
    current_numbers = _numbered_lines(current)
    if previous_numbers and current_numbers:
        return current_numbers[0] == previous_numbers[-1] + 1
    return not previous_numbers and not current_numbers


def _numbered_lines(unit: StructureUnit) -> tuple[int, ...]:
    numbers: list[int] = []
    for line in unit.text.split("\n"):
        match = _NUMBERED_LINE_RE.match(line)
        if match is not None:
            numbers.append(int(match.group("number")))
    return tuple(numbers)
