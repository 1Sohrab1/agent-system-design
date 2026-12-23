"""Manifest-gated local retrieval foundation with no LLM orchestration."""

from study_agent.retrieval.config import RetrievalConfig, RetrievalStrategy
from study_agent.retrieval.engine import (
    RetrievalResult,
    RetrievalStatus,
    RetrievedEvidence,
    retrieve_chunks,
)
from study_agent.retrieval.errors import (
    RetrievalConfigurationError,
    RetrievalError,
    RetrievalQueryError,
    RetrievalValidationError,
    SimilarityError,
    VectorDimensionMismatchError,
    VectorValidationError,
)
from study_agent.retrieval.query import QueryEmbedding, embed_query
from study_agent.retrieval.similarity import (
    VectorInput,
    cosine_similarity,
    is_zero_vector,
    validate_embedding_vector,
)

__all__ = [
    "QueryEmbedding",
    "RetrievalConfig",
    "RetrievalConfigurationError",
    "RetrievalError",
    "RetrievalQueryError",
    "RetrievalResult",
    "RetrievalStatus",
    "RetrievalStrategy",
    "RetrievalValidationError",
    "RetrievedEvidence",
    "SimilarityError",
    "VectorDimensionMismatchError",
    "VectorInput",
    "VectorValidationError",
    "cosine_similarity",
    "embed_query",
    "is_zero_vector",
    "retrieve_chunks",
    "validate_embedding_vector",
]
