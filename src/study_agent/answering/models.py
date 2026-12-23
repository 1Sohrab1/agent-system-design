"""Immutable typed models for grounded answers and prompt assembly."""

from __future__ import annotations

from enum import StrEnum
from typing import Self

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StrictInt,
    StrictStr,
    model_validator,
)

from study_agent.chat.models import ChatMessage

_SHA256_PATTERN = r"^[0-9a-f]{64}$"
_EVIDENCE_ID_PATTERN = r"^E[1-9][0-9]*$"


class AnswerStatus(StrEnum):
    """Outcome of one grounded question request."""

    ANSWERED = "answered"
    NO_RELEVANT_RESULTS = "no_relevant_results"
    INSUFFICIENT_EVIDENCE = "insufficient_evidence"


class PromptEvidence(BaseModel):
    """One bounded evidence item with a deterministic request-local identifier."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    evidence_id: StrictStr = Field(pattern=_EVIDENCE_ID_PATTERN)
    chunk_id: StrictStr = Field(pattern=_SHA256_PATTERN)
    source_filename: StrictStr = Field(min_length=1)
    page_start: StrictInt = Field(ge=1)
    page_end: StrictInt = Field(ge=1)
    heading_path: tuple[str, ...] = ()
    text: StrictStr = Field(min_length=1)

    @model_validator(mode="after")
    def _validate_pages(self) -> Self:
        if self.page_start > self.page_end:
            raise ValueError("page_start must be less than or equal to page_end")
        return self


class Citation(BaseModel):
    """A validated citation resolved to actual retrieved chunk metadata.

    Page numbers, source filenames, and chunk identifiers always come from the
    retrieved evidence, never from model-generated text.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    evidence_id: StrictStr = Field(pattern=_EVIDENCE_ID_PATTERN)
    chunk_id: StrictStr = Field(pattern=_SHA256_PATTERN)
    source_filename: StrictStr = Field(min_length=1)
    page_start: StrictInt = Field(ge=1)
    page_end: StrictInt = Field(ge=1)

    @model_validator(mode="after")
    def _validate_pages(self) -> Self:
        if self.page_start > self.page_end:
            raise ValueError("page_start must be less than or equal to page_end")
        return self

    @property
    def page_range(self) -> str:
        """Return a compact page label such as ``"4"`` or ``"4-5"``."""

        if self.page_start == self.page_end:
            return str(self.page_start)
        return f"{self.page_start}-{self.page_end}"


class PromptAssembly(BaseModel):
    """Deterministic prompt messages and the evidence they contain."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    messages: tuple[ChatMessage, ...] = Field(min_length=1)
    evidence: tuple[PromptEvidence, ...] = ()
    excluded_evidence_chunk_ids: tuple[str, ...] = ()
    omitted_history_messages: StrictInt = Field(default=0, ge=0)


class AnswerResult(BaseModel):
    """One grounded answer outcome before conversation metadata is attached."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    status: AnswerStatus
    answer: StrictStr = Field(min_length=1)
    citations: tuple[Citation, ...] = ()
    excluded_evidence_count: StrictInt = Field(default=0, ge=0)

    @model_validator(mode="after")
    def _validate_citation_presence(self) -> Self:
        if self.status is AnswerStatus.ANSWERED and not self.citations:
            raise ValueError("answered results must include at least one validated citation")
        if self.status is not AnswerStatus.ANSWERED and self.citations:
            raise ValueError("abstention results must not include citations")
        return self
