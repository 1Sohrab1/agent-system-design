"""Retrieval-grounded prompt assembly, citation validation, and orchestration."""

from study_agent.answering.citations import (
    parse_citation_identifiers,
    resolve_citations,
)
from study_agent.answering.config import GenerationConfig
from study_agent.answering.errors import (
    AnsweringConfigurationError,
    AnsweringError,
    AnsweringValidationError,
    CitationValidationError,
)
from study_agent.answering.models import (
    AnswerResult,
    AnswerStatus,
    Citation,
    PromptAssembly,
    PromptEvidence,
)
from study_agent.answering.prompt import (
    SYSTEM_INSTRUCTION,
    build_prompt,
    validate_question,
)
from study_agent.answering.service import (
    INSUFFICIENT_EVIDENCE_ANSWER,
    NO_RELEVANT_RESULTS_ANSWER,
    AnsweringService,
)

__all__ = [
    "INSUFFICIENT_EVIDENCE_ANSWER",
    "NO_RELEVANT_RESULTS_ANSWER",
    "SYSTEM_INSTRUCTION",
    "AnswerResult",
    "AnswerStatus",
    "AnsweringConfigurationError",
    "AnsweringError",
    "AnsweringService",
    "AnsweringValidationError",
    "Citation",
    "CitationValidationError",
    "GenerationConfig",
    "PromptAssembly",
    "PromptEvidence",
    "build_prompt",
    "parse_citation_identifiers",
    "resolve_citations",
    "validate_question",
]
