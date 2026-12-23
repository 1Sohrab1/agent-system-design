"""Parse and validate answer citations against supplied evidence identifiers.

The documented citation format is ``[E1]``. A comma-separated list such as
``[E1, E2]`` is accepted as a shorthand, and multiple separate brackets are
also accepted. Malformed or unknown identifiers are rejected; no identifier is
ever invented or silently remapped.
"""

from __future__ import annotations

import re
from collections.abc import Sequence

from study_agent.answering.errors import CitationValidationError
from study_agent.answering.models import Citation, PromptEvidence

_BRACKET_PATTERN = re.compile(r"\[([^\[\]\n]{1,120})\]")
_CITATION_CANDIDATE_PATTERN = re.compile(r"^[Ee](?:[0-9]|$|[,\s])")
_VALID_ID_PATTERN = re.compile(r"^E[1-9][0-9]*$")


def parse_citation_identifiers(text: str) -> tuple[str, ...]:
    """Return unique cited evidence identifiers in order of first appearance."""

    if not isinstance(text, str):
        raise CitationValidationError("answer text must be a string")

    identifiers: list[str] = []
    seen: set[str] = set()

    for match in _BRACKET_PATTERN.finditer(text):
        raw = match.group(1).strip()
        if not raw or _CITATION_CANDIDATE_PATTERN.match(raw) is None:
            continue
        for part in raw.split(","):
            token = part.strip()
            if _VALID_ID_PATTERN.fullmatch(token) is None:
                raise CitationValidationError(
                    f"malformed citation identifier {_safe_token(token)!r}",
                )
            if token not in seen:
                seen.add(token)
                identifiers.append(token)
    return tuple(identifiers)


def resolve_citations(
    answer_text: str,
    evidence: Sequence[PromptEvidence],
    *,
    require_citation: bool = True,
) -> tuple[Citation, ...]:
    """Validate cited identifiers and resolve them to actual evidence metadata.

    Unknown identifiers, malformed identifiers, and answers with evidence but
    no citations (when ``require_citation`` is true) raise
    :class:`CitationValidationError`. Model-supplied page numbers or filenames
    are never read; resolved citations use only retrieved chunk metadata.
    """

    items = _validate_evidence(evidence)
    by_id = {item.evidence_id: item for item in items}
    identifiers = parse_citation_identifiers(answer_text)

    resolved: list[Citation] = []
    for identifier in identifiers:
        item = by_id.get(identifier)
        if item is None:
            raise CitationValidationError(f"unknown citation identifier {identifier!r}")
        resolved.append(
            Citation(
                evidence_id=item.evidence_id,
                chunk_id=item.chunk_id,
                source_filename=item.source_filename,
                page_start=item.page_start,
                page_end=item.page_end,
            ),
        )

    if items and require_citation and not resolved:
        raise CitationValidationError("answer must cite at least one supplied evidence identifier")
    return tuple(resolved)


def _validate_evidence(evidence: object) -> tuple[PromptEvidence, ...]:
    if isinstance(evidence, (str, bytes, bytearray, memoryview)) or not isinstance(
        evidence,
        Sequence,
    ):
        raise CitationValidationError("evidence must be a sequence of prompt evidence items")
    values = tuple(evidence)
    seen_ids: set[str] = set()
    for index, item in enumerate(values):
        if not isinstance(item, PromptEvidence):
            raise CitationValidationError(
                f"evidence item at index {index} must be a PromptEvidence instance",
            )
        if item.evidence_id in seen_ids:
            raise CitationValidationError(
                f"duplicate evidence identifier {item.evidence_id!r}",
            )
        seen_ids.add(item.evidence_id)
    return values


def _safe_token(token: str) -> str:
    cleaned = "".join(character if character.isprintable() else " " for character in token)
    cleaned = " ".join(cleaned.split())
    if len(cleaned) > 40:
        return cleaned[:40] + "..."
    return cleaned
