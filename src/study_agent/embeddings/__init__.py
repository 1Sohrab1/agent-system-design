"""Immutable embedding contracts, configuration, and typed embedding failures."""

from study_agent.embeddings.batching import compute_input_sha256, plan_embedding_batches
from study_agent.embeddings.chunk_input import read_embedding_chunks
from study_agent.embeddings.config import EmbeddingConfig
from study_agent.embeddings.errors import (
    EmbeddingConfigurationError,
    EmbeddingError,
    EmbeddingInputError,
    EmbeddingPersistenceError,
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
from study_agent.embeddings.persistence import (
    DEFAULT_EMBEDDINGS_DIR,
    EmbeddingCheckpoint,
    checkpoint_path_for,
    default_embeddings_output_path,
    publish_checkpoint,
    read_embedding_records,
)
from study_agent.embeddings.pipeline import (
    EmbeddingRun,
    embed_chunk_jsonl,
    embed_chunks,
    run_embedding_pipeline,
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
    "DEFAULT_EMBEDDINGS_DIR",
    "EMBEDDING_VERSION",
    "MAX_RESPONSE_BYTES",
    "EmbeddingBatch",
    "EmbeddingCheckpoint",
    "EmbeddingConfig",
    "EmbeddingConfigurationError",
    "EmbeddingError",
    "EmbeddingHttpResponse",
    "EmbeddingHttpTransport",
    "EmbeddingInputError",
    "EmbeddingPersistenceError",
    "EmbeddingProvider",
    "EmbeddingProviderError",
    "EmbeddingRecord",
    "EmbeddingResponseError",
    "EmbeddingRun",
    "EmbeddingUsage",
    "EmbeddingVector",
    "EmbeddingsOutputExistsError",
    "EmbeddingsOutputPathError",
    "OpenRouterEmbeddingProvider",
    "UrllibEmbeddingTransport",
    "checkpoint_path_for",
    "compute_input_sha256",
    "default_embeddings_output_path",
    "embed_chunk_jsonl",
    "embed_chunks",
    "plan_embedding_batches",
    "publish_checkpoint",
    "read_embedding_chunks",
    "read_embedding_records",
    "run_embedding_pipeline",
]
