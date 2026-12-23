"""Typed failures for local embedding retrieval and query embedding helpers."""

from __future__ import annotations


class RetrievalError(Exception):
    """Base class for all retrieval-layer failures."""


class RetrievalConfigurationError(RetrievalError):
    """Raised when retrieval configuration or a request parameter is invalid."""

    def __init__(self, detail: str) -> None:
        self.detail = detail
        super().__init__(f"Invalid retrieval configuration: {detail}.")


class RetrievalQueryError(RetrievalError):
    """Raised when a query cannot be validated or embedded safely."""

    def __init__(self, detail: str) -> None:
        self.detail = detail
        super().__init__(f"Invalid retrieval query: {detail}.")


class RetrievalValidationError(RetrievalError):
    """Raised when retrieval inputs do not satisfy the required contracts."""

    def __init__(self, detail: str) -> None:
        self.detail = detail
        super().__init__(f"Invalid retrieval input: {detail}.")


class SimilarityError(RetrievalError):
    """Base class for vector validation and similarity failures."""

    def __init__(self, detail: str) -> None:
        self.detail = detail
        super().__init__(f"Invalid embedding vector: {detail}.")


class VectorValidationError(SimilarityError):
    """Raised when a vector is empty, non-numeric, or non-finite."""


class VectorDimensionMismatchError(SimilarityError):
    """Raised when two vectors have different dimensions."""

    def __init__(self, expected: int, actual: int) -> None:
        self.expected = expected
        self.actual = actual
        super().__init__(
            f"dimension mismatch (expected {expected}, got {actual})",
        )
