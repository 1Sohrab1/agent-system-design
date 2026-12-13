from __future__ import annotations

import pytest

from study_agent.cleaning.normalize import (
    collapse_blank_lines,
    find_suspicious_characters,
    normalize_line_endings,
    normalize_persian_characters,
    remove_repeated_footer,
    replace_ligatures,
    strip_page_edges,
    strip_trailing_whitespace,
)


def test_normalize_line_endings_handles_crlf_and_bare_cr() -> None:
    text, count = normalize_line_endings("a\r\nb\rc\n")

    assert text == "a\nb\nc\n"
    assert count == 2


def test_normalize_line_endings_leaves_lf_unchanged() -> None:
    text, count = normalize_line_endings("a\nb\n")

    assert text == "a\nb\n"
    assert count == 0


def test_strip_trailing_whitespace_preserves_leading_indentation() -> None:
    text, count = strip_trailing_whitespace("  code   \n\ttext\t\n")

    assert text == "  code\n\ttext\n"
    assert count == 2


def test_strip_trailing_whitespace_preserves_unusual_whitespace() -> None:
    source = "a\x0b\nb\x0c\nc\xa0\nd\x1c\ne\x85\n"

    text, count = strip_trailing_whitespace(source)

    assert text == source
    assert count == 0


def test_collapse_blank_lines_preserves_single_paragraph_break() -> None:
    text, count = collapse_blank_lines("a\n\nb\n\n\n\nc\n\n")

    assert text == "a\n\nb\n\nc\n\n"
    assert count == 1


def test_strip_page_edges_preserves_first_line_indentation() -> None:
    text, count = strip_page_edges("\n\n  indented\n\ntext\n\n\n")

    assert text == "  indented\n\ntext"
    assert count > 0


def test_replace_ligatures_expands_common_forms() -> None:
    text, count = replace_ligatures("\ufb00 \ufb01 \ufb02 \ufb03 \ufb04 \ufb05 \ufb06")

    assert text == "ff fi fl ffi ffl st st"
    assert count == 7


def test_normalize_persian_yeh_and_kaf() -> None:
    text, count = normalize_persian_characters("\u064a\u0643 \u06cc \u06a9")

    assert text == "\u06cc\u06a9 \u06cc \u06a9"
    assert count == 2


def test_normalize_persian_presentation_forms() -> None:
    presentation_forms = "\ufef1\ufef2\ufef3\ufef4\ufb8e\ufb8f\ufb90\ufb91"

    text, count = normalize_persian_characters(presentation_forms)

    assert text == "\u06cc\u06cc\u06cc\u06cc\u06a9\u06a9\u06a9\u06a9"
    assert count == 8


def test_persian_normalization_preserves_latin_and_symbols() -> None:
    source = "ENTITY dff IS PORT (clk, rst: IN STD_LOGIC); a <= b and c /= d;"

    text, count = normalize_persian_characters(source)

    assert text == source
    assert count == 0


def test_ligature_and_persian_normalization_preserve_math_and_vhdl() -> None:
    source = "x := 2#1010#; a <= b; \u20180\u2019 \u2013 \u2014 \u00bc \u00a4 \u2030"

    text, count = replace_ligatures(source)
    text, persian_count = normalize_persian_characters(text)

    assert text == source
    assert count == 0
    assert persian_count == 0


def test_remove_repeated_footer_only_removes_trailing_lines() -> None:
    text, count = remove_repeated_footer("body\nline\nTLFeBOOK\n\n", {"TLFeBOOK"})

    assert text == "body\nline\n\n"
    assert count == 1


def test_remove_repeated_footer_does_not_remove_a_matching_body_line() -> None:
    text, count = remove_repeated_footer("TLFeBOOK\nbody", {"TLFeBOOK"})

    assert text == "TLFeBOOK\nbody"
    assert count == 0


def test_remove_repeated_footer_collapses_multiple_trailing_matches() -> None:
    text, count = remove_repeated_footer("body\nTLFeBOOK\nTLFeBOOK\n", {"TLFeBOOK"})

    assert text == "body\n"
    assert count == 2


def test_suspicious_characters_are_reported_but_not_replaced() -> None:
    warnings = find_suspicious_characters("a\x02b \u00bc c \u00a4 d \u2030 e")

    assert [warning.code for warning in warnings] == ["suspicious_character"] * 4
    messages = " ".join(warning.message for warning in warnings)
    assert "U+0002" in messages
    assert "U+00BC" in messages
    assert "U+00A4" in messages
    assert "U+2030" in messages
    assert all(warning.line_number == 1 for warning in warnings)


def test_suspicious_detection_reports_replacement_and_private_use() -> None:
    warnings = find_suspicious_characters("\ufffd \ue000")

    messages = " ".join(warning.message for warning in warnings)
    assert "U+FFFD" in messages
    assert "U+E000" in messages


def test_suspicious_detection_ignores_normal_typography_and_persian() -> None:
    warnings = find_suspicious_characters("\u20180\u2019 \u2013 \u2014 \u06cc \u06a9 \ufb01")

    assert warnings == ()


def test_suspicious_detection_reports_line_number() -> None:
    warnings = find_suspicious_characters("first\nsecond \u00bc")

    assert len(warnings) == 1
    assert warnings[0].line_number == 2


def test_suspicious_detection_reports_c0_and_c1_controls() -> None:
    warnings = find_suspicious_characters("a\x02b\x0bc\x0cd\x1ce\x85f\x7fg")

    messages = " ".join(warning.message for warning in warnings)
    for code_point in ("U+0002", "U+000B", "U+000C", "U+001C", "U+007F", "U+0085"):
        assert code_point in messages
    assert len(warnings) == 6


def test_suspicious_detection_reports_nbsp_as_unusual_whitespace() -> None:
    warnings = find_suspicious_characters("a\xa0b")

    assert len(warnings) == 1
    assert "U+00A0" in warnings[0].message
    assert "unusual whitespace character" in warnings[0].message


def test_suspicious_detection_counts_line_separator_controls_on_their_line() -> None:
    warnings = find_suspicious_characters("first\nsecond\x0bthird")

    assert [warning.line_number for warning in warnings] == [2]


@pytest.mark.parametrize("max_blank_lines", [-1])
def test_collapse_blank_lines_rejects_negative_limit(max_blank_lines: int) -> None:
    with pytest.raises(ValueError):
        collapse_blank_lines("a\n\nb", max_blank_lines=max_blank_lines)
