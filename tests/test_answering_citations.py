from __future__ import annotations

import pytest

from study_agent.answering import (
    Citation,
    CitationValidationError,
    PromptEvidence,
    parse_citation_identifiers,
    resolve_citations,
)


def _item(
    evidence_id: str,
    *,
    chunk_id: str | None = None,
    source_filename: str = "book.pdf",
    page_start: int = 10,
    page_end: int | None = None,
) -> PromptEvidence:
    return PromptEvidence(
        evidence_id=evidence_id,
        chunk_id=chunk_id if chunk_id is not None else evidence_id.lower().ljust(64, "0"),
        source_filename=source_filename,
        page_start=page_start,
        page_end=page_start if page_end is None else page_end,
        text="Evidence text.",
    )


def test_valid_single_and_multiple_citations_resolve_to_actual_metadata() -> None:
    evidence = (
        _item("E1", chunk_id="a" * 64, page_start=10, page_end=11),
        _item("E2", chunk_id="b" * 64, source_filename="other.pdf", page_start=20),
    )

    single = resolve_citations("Answer with citation [E1].", evidence)
    assert single == (
        Citation(
            evidence_id="E1",
            chunk_id="a" * 64,
            source_filename="book.pdf",
            page_start=10,
            page_end=11,
        ),
    )
    assert single[0].page_range == "10-11"

    multiple = resolve_citations("First [E1] and second [E2][E1].", evidence)
    assert [citation.evidence_id for citation in multiple] == ["E1", "E2"]

    comma_list = resolve_citations("Combined [E1, E2].", evidence)
    assert [citation.evidence_id for citation in comma_list] == ["E1", "E2"]
    assert comma_list[1] == Citation(
        evidence_id="E2",
        chunk_id="b" * 64,
        source_filename="other.pdf",
        page_start=20,
        page_end=20,
    )


def test_multiple_citations_keep_first_appearance_order() -> None:
    evidence = (_item("E1"), _item("E2"))
    assert parse_citation_identifiers("[E2] then [E1] then [E2]") == ("E2", "E1")
    assert [citation.evidence_id for citation in resolve_citations("[E2, E1]", evidence)] == [
        "E2",
        "E1",
    ]


def test_unknown_citation_identifier_is_rejected() -> None:
    evidence = (_item("E1"),)

    with pytest.raises(CitationValidationError, match="unknown citation identifier 'E99'"):
        resolve_citations("Answer [E99].", evidence)


@pytest.mark.parametrize(
    "token",
    ["[E]", "[E0]", "[E01]", "[E1a]", "[e1]", "[E 1]", "[E1; E2]", "[E1,]", "[E1 E2]"],
)
def test_malformed_citation_identifiers_are_rejected(token: str) -> None:
    evidence = (_item("E1"),)

    with pytest.raises(CitationValidationError, match="malformed citation identifier"):
        resolve_citations(f"Answer {token}.", evidence)


def test_fabricated_page_numbers_and_filenames_in_text_are_not_trusted() -> None:
    evidence = _item("E1", chunk_id="a" * 64, source_filename="real.pdf", page_start=7)

    citations = resolve_citations(
        "According to fake.pdf page 999, [E1] explains it.",
        (evidence,),
    )

    assert len(citations) == 1
    assert citations[0].source_filename == "real.pdf"
    assert citations[0].page_start == 7
    assert citations[0].page_end == 7
    assert citations[0].chunk_id == "a" * 64


def test_answer_with_evidence_but_no_citations_is_rejected() -> None:
    evidence = (_item("E1"),)

    with pytest.raises(CitationValidationError, match="must cite at least one"):
        resolve_citations("An ungrounded claim.", evidence)

    assert resolve_citations("An ungrounded claim.", evidence, require_citation=False) == ()
    assert (
        resolve_citations("Array index [0] and code [Example].", evidence, require_citation=False)
        == ()
    )


def test_absent_evidence_produces_no_citations_and_rejects_claims() -> None:
    assert resolve_citations("No evidence answer.", ()) == ()
    with pytest.raises(CitationValidationError, match="unknown citation identifier 'E1'"):
        resolve_citations("Fabricated [E1].", ())


def test_citation_parser_ignores_non_citation_brackets() -> None:
    assert parse_citation_identifiers("VHDL vector index [0], [1] and [Example]") == ()
    assert parse_citation_identifiers("Cite [E1] and keep [0].") == ("E1",)


def test_duplicate_evidence_identifiers_and_invalid_inputs_are_rejected() -> None:
    with pytest.raises(CitationValidationError, match="duplicate evidence"):
        resolve_citations("Answer [E1].", (_item("E1"), _item("E1")))
    with pytest.raises(CitationValidationError, match="string"):
        parse_citation_identifiers(123)  # type: ignore[arg-type]
    with pytest.raises(CitationValidationError, match="PromptEvidence"):
        resolve_citations("Answer [E1].", ("bad",))  # type: ignore[arg-type]
