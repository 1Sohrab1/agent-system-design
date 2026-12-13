"""Small deterministic text transformations used by the cleaning pipeline.

Each function returns the transformed text and a count of changes. Functions do
not mutate their input and do not guess the meaning of corrupted characters.
"""

from __future__ import annotations

import re
import unicodedata
from collections import Counter
from collections.abc import Iterable

from study_agent.cleaning.models import CleaningWarning

# Common Latin ligatures with unambiguous expansions.
LIGATURE_MAP: dict[str, str] = {
    "\ufb00": "ff",
    "\ufb01": "fi",
    "\ufb02": "fl",
    "\ufb03": "ffi",
    "\ufb04": "ffl",
    "\ufb05": "st",
    "\ufb06": "st",
}

# Arabic variants and their Persian counterparts. Presentation forms are
# normalized to the base letter because they are contextual glyph variants.
PERSIAN_CHARACTER_MAP: dict[str, str] = {
    "\u064a": "\u06cc",  # ARABIC YEH -> FARSI YEH
    "\u0643": "\u06a9",  # ARABIC KAF -> KEHEH
    "\ufef1": "\u06cc",  # YEH isolated form
    "\ufef2": "\u06cc",  # YEH final form
    "\ufef3": "\u06cc",  # YEH initial form
    "\ufef4": "\u06cc",  # YEH medial form
    "\ufb8e": "\u06a9",  # KEHEH isolated form
    "\ufb8f": "\u06a9",  # KEHEH final form
    "\ufb90": "\u06a9",  # KEHEH initial form
    "\ufb91": "\u06a9",  # KEHEH medial form
}

# Characters observed as font-encoding anomalies in the source PDF. Their
# intended meaning is not inferred or substituted.
_SUSPICIOUS_EXPLANATIONS: dict[int, str] = {
    0x00A4: "font-encoding anomaly; intended characters are not inferred",
    0x00BC: "font-encoding anomaly; intended operator is not inferred",
    0x2030: "font-encoding anomaly; intended characters are not inferred",
}


def normalize_line_endings(text: str) -> tuple[str, int]:
    """Convert CRLF and bare CR line endings to LF."""

    crlf_count = text.count("\r\n")
    bare_cr_count = text.count("\r") - crlf_count
    if crlf_count == 0 and bare_cr_count == 0:
        return text, 0
    return text.replace("\r\n", "\n").replace("\r", "\n"), crlf_count + bare_cr_count


def strip_trailing_whitespace(text: str) -> tuple[str, int]:
    """Remove trailing ASCII spaces and tabs from every line.

    Leading whitespace is preserved so code indentation and paragraph
    indentation survive. Other whitespace characters, including control
    characters and non-breaking spaces, are preserved for explicit reporting.
    """

    lines = text.split("\n")
    changed = 0
    result: list[str] = []
    for line in lines:
        stripped = line.rstrip(" \t")
        if stripped != line:
            changed += 1
        result.append(stripped)
    return "\n".join(result), changed


def collapse_blank_lines(text: str, *, max_blank_lines: int = 1) -> tuple[str, int]:
    """Collapse runs of more than ``max_blank_lines`` blank lines."""

    if max_blank_lines < 0:
        raise ValueError("max_blank_lines must be non-negative")

    pattern = re.compile(r"\n{" + str(max_blank_lines + 2) + r",}")
    collapsed = 0

    def replace(_match: re.Match[str]) -> str:
        nonlocal collapsed
        collapsed += 1
        return "\n" * (max_blank_lines + 1)

    return pattern.sub(replace, text), collapsed


def strip_page_edges(text: str) -> tuple[str, int]:
    """Remove leading and trailing blank lines without touching indentation."""

    cleaned = text.strip("\n")
    return cleaned, len(text) - len(cleaned)


def replace_ligatures(text: str) -> tuple[str, int]:
    """Replace unambiguous Latin typographic ligatures."""

    result: list[str] = []
    replaced = 0
    for character in text:
        replacement = LIGATURE_MAP.get(character)
        if replacement is None:
            result.append(character)
        else:
            result.append(replacement)
            replaced += 1
    return "".join(result), replaced


def normalize_persian_characters(text: str) -> tuple[str, int]:
    """Normalize Arabic Yeh/Kaf variants to Persian forms.

    Latin text, digits, mathematical symbols, and VHDL identifiers are not
    touched.
    """

    result: list[str] = []
    replaced = 0
    for character in text:
        replacement = PERSIAN_CHARACTER_MAP.get(character)
        if replacement is None:
            result.append(character)
        else:
            result.append(replacement)
            replaced += 1
    return "".join(result), replaced


def normalize_line_for_matching(line: str) -> str:
    """Collapse whitespace in a line for comparison, not for output."""

    return " ".join(line.split())


def first_nonempty_line(text: str) -> str | None:
    """Return the first non-empty line normalized for matching."""

    for line in text.splitlines():
        normalized = normalize_line_for_matching(line)
        if normalized:
            return normalized
    return None


def last_nonempty_line(text: str) -> str | None:
    """Return the last non-empty line normalized for matching."""

    for line in reversed(text.splitlines()):
        normalized = normalize_line_for_matching(line)
        if normalized:
            return normalized
    return None


def remove_repeated_footer(text: str, footers: Iterable[str]) -> tuple[str, int]:
    """Remove matching repeated footer lines from the end of a page.

    Only trailing non-empty lines are considered. A matching string elsewhere
    on the page is left untouched.
    """

    footer_set = set(footers)
    if not footer_set:
        return text, 0

    lines = text.split("\n")
    removed = 0
    while lines:
        index = next(
            (i for i in range(len(lines) - 1, -1, -1) if normalize_line_for_matching(lines[i])),
            None,
        )
        if index is None:
            break
        if normalize_line_for_matching(lines[index]) not in footer_set:
            break
        del lines[index]
        removed += 1
    return "\n".join(lines), removed


def find_suspicious_characters(text: str) -> tuple[CleaningWarning, ...]:
    """Report suspicious characters without changing them."""

    counts: Counter[str] = Counter()
    first_line: dict[str, int] = {}

    # Split on LF only. ``str.splitlines()`` treats several C0/C1 controls and
    # Unicode separators as line boundaries, which would hide them from this
    # scan.
    for line_number, line in enumerate(text.split("\n"), start=1):
        for character in line:
            if _suspicious_reason(character) is None:
                continue
            counts[character] += 1
            first_line.setdefault(character, line_number)

    warnings: list[CleaningWarning] = []
    for character in sorted(counts, key=ord):
        reason = _suspicious_reason(character)
        if reason is None:
            continue
        warnings.append(
            CleaningWarning(
                code="suspicious_character",
                message=(
                    f"Preserved suspicious character U+{ord(character):04X} {character!r} "
                    f"({counts[character]} occurrence(s)); {reason}."
                ),
                line_number=first_line[character],
            )
        )
    return tuple(warnings)


def _suspicious_reason(character: str) -> str | None:
    if character in "\n\t":
        return None
    code = ord(character)
    if code < 0x20 or 0x7F <= code <= 0x9F:
        return "control character"
    if code == 0xFFFD:
        return "Unicode replacement character"
    if 0xE000 <= code <= 0xF8FF:
        return "private-use character"
    if character != " " and unicodedata.category(character) in {"Zs", "Zl", "Zp"}:
        return "unusual whitespace character"
    return _SUSPICIOUS_EXPLANATIONS.get(code)
