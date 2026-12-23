"""Immutable embedding contracts, configuration, and typed embedding failures."""

from study_agent.embeddings.batching import compute_input_sha256, plan_embedding_batches
from study_agent.embeddings.chunk_input import read_embedding_chunks
from study_agent.embeddings.config import EmbeddingConfig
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
from study_agent.embeddings.pipeline import (
    embed_chunk_jsonl,
    embed_chunks,
)
from study_agent.embeddings.provider import (
    EmbeddingProvider,
    OpenRouterEmbeddingProvider,
)
from study_agent.embeddings.transport import (
    MAX_RESPONSE_BYTES,
    EmbeddingHttpResponse,
    EmbeddingHttpTransport,
    UrllibEmbeddingTransport,
)
from study_agent.embeddings.version import EMBEDDING_VERSION

__all__ = [
    "EMBEDDING_VERSION",
    "MAX_RESPONSE_BYTES",
    "EmbeddingBatch",
    "EmbeddingConfig",
    "EmbeddingConfigurationError",
    "EmbeddingError",
    "EmbeddingHttpResponse",
    "EmbeddingHttpTransport",
    "EmbeddingInputError",
    "EmbeddingProvider",
    "EmbeddingProviderError",
    "EmbeddingRecord",
    "EmbeddingResponseError",
    "EmbeddingUsage",
    "EmbeddingVector",
    "EmbeddingsOutputExistsError",
    "EmbeddingsOutputPathError",
    "OpenRouterEmbeddingProvider",
    "UrllibEmbeddingTransport",
    "compute_input_sha256",
    "embed_chunk_jsonl",
    "embed_chunks",
    "plan_embedding_batches",
    "read_embedding_chunks",
]
