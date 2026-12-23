"""Typed failures for grounded answer generation and citation validation."""

from __future__ import annotations


class AnsweringError(Exception):
    """Base class for all answer-generation failures."""


class AnsweringConfigurationError(AnsweringError):
    """Raised when answer-generation components are configured invalidly."""

    def __init__(self, detail: str) -> None:
        self.detail = detail
        super().__init__(f"Invalid answering configuration: {detail}.")


class AnsweringValidationError(AnsweringError):
    """Raised when a student question or answer request is invalid."""

    def __init__(self, detail: str) -> None:
        self.detail = detail
        super().__init__(f"Invalid answering request: {detail}.")


class CitationValidationError(AnsweringError):
    """Raised when generated answer citations are malformed or untraceable."""

    def __init__(self, detail: str) -> None:
        self.detail = detail
        super().__init__(f"Invalid answer citations: {detail}.")
