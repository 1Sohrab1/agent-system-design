"""Conservative repeated header and footer detection.

The detector only compares page-edge lines across a batch. It removes an exact
footer line only when it appears at the bottom of every page and looks like
furniture. Header lines are never removed because they can contain chapter
titles or meaningful page numbers; repeated header candidates are reported
instead.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass

from study_agent.cleaning.normalize import (
    first_nonempty_line,
    last_nonempty_line,
    normalize_line_for_matching,
)
from study_agent.extraction.models import ExtractedPage

_DIGIT_RUN = re.compile(r"\d+")

# The source corpus uses this publication watermark. Only known watermarks are
# eligible for automatic removal; unknown single-token lines are preserved as
# possible VHDL text, identifiers, diagram labels, or meaningful content.
_KNOWN_SAFE_FOOTERS = frozenset({"TLFeBOOK"})

_CODE_MARKERS = (
    "<=",
    ":=",
    ";",
    "--",
    "'",
    '"',
    "(",
    ")",
    "[",
    "]",
    "{",
    "}",
    "=",
    "+",
    "*",
    "/",
    "<",
    ">",
    "&",
)


@dataclass(frozen=True)
class PageFurniture:
    """Cross-page furniture decisions for one cleaning batch."""

    removable_footers: frozenset[str] = frozenset()
    preserved_header_templates: frozenset[str] = frozenset()
    preserved_footer_templates: frozenset[str] = frozenset()


def detect_page_furniture(pages: Sequence[ExtractedPage]) -> PageFurniture:
    """Detect furniture candidates using only page-edge lines.

    At least two pages are required for any cross-page evidence. A single page
    produces no furniture decisions.
    """

    if len(pages) < 2:
        return PageFurniture()

    header_lines = [first_nonempty_line(page.raw_text) for page in pages]
    footer_lines = [last_nonempty_line(page.raw_text) for page in pages]

    header_templates = Counter(_template(line) for line in header_lines if line is not None)
    footer_templates = Counter(_template(line) for line in footer_lines if line is not None)
    exact_footers = Counter(line for line in footer_lines if line is not None)

    preserved_headers = frozenset(
        template for template, count in header_templates.items() if count >= 2
    )

    removable = frozenset(
        line
        for line, count in exact_footers.items()
        if count == len(pages) and _is_safe_footer(line)
    )
    preserved_footers = {
        _template(line)
        for line, count in exact_footers.items()
        if count == len(pages) and not _is_safe_footer(line)
    }
    # A standalone page-number footer is preserved rather than removed because
    # a bare number can also be a meaningful page reference.
    preserved_footers.update(
        template for template, count in footer_templates.items() if count >= 2 and template == "#"
    )

    return PageFurniture(
        removable_footers=removable,
        preserved_header_templates=preserved_headers,
        preserved_footer_templates=frozenset(preserved_footers),
    )


def header_template(line: str) -> str:
    """Return the digit-masked template used for header detection."""

    return _template(normalize_line_for_matching(line))


def footer_template(line: str) -> str:
    """Return the digit-masked template used for footer detection."""

    return _template(normalize_line_for_matching(line))


def _template(line: str) -> str:
    return _DIGIT_RUN.sub("#", normalize_line_for_matching(line))


def _is_safe_footer(line: str) -> bool:
    """Return whether an exact repeated footer may be removed confidently.

    Only known publication watermarks are eligible. Every other no-space
    single-token line is treated as possible VHDL text, an identifier, a
    diagram label, a number-prefixed code line, or meaningful content and is
    therefore preserved.
    """

    if not 4 <= len(line) <= 80:
        return False
    if " " in line:
        return False
    if line.islower():
        return False
    if not any(character.isalpha() for character in line):
        return False
    if _looks_like_code(line):
        return False
    return line in _KNOWN_SAFE_FOOTERS


def _looks_like_code(line: str) -> bool:
    if re.match(r"^\d", line):
        return True
    return any(marker in line for marker in _CODE_MARKERS)
