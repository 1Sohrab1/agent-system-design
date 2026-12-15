"""Immutable embedding contracts and typed embedding failures."""

from study_agent.embeddings.errors import (
    EmbeddingConfigurationError,
    EmbeddingError,
    EmbeddingInputError,
    EmbeddingProviderError,
    EmbeddingResponseError,
    EmbeddingsOutputExistsError,
    EmbeddingsOutputPathError,
)
from study_agent.embeddings.models import (
    EmbeddingBatch,
    EmbeddingRecord,
    EmbeddingUsage,
    EmbeddingVector,
)

__all__ = [
    "EmbeddingBatch",
    "EmbeddingConfigurationError",
    "EmbeddingError",
    "EmbeddingInputError",
    "EmbeddingProviderError",
    "EmbeddingRecord",
    "EmbeddingResponseError",
    "EmbeddingUsage",
    "EmbeddingVector",
    "EmbeddingsOutputExistsError",
    "EmbeddingsOutputPathError",
]
