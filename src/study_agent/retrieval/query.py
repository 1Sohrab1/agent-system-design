"""Explicit, injectable boundary for embedding one user query.

This module never creates a provider, reads credentials, or performs network
requests on its own. Callers must supply an existing ``EmbeddingProvider``;
only the user's query text is sent to it, as a single-item batch.
"""

from __future__ import annotations

from dataclasses import dataclass

from study_agent.embeddings.config import EmbeddingConfig
from study_agent.embeddings.models import EmbeddingBatch, EmbeddingVector
from study_agent.embeddings.provider import EmbeddingProvider
from study_agent.retrieval.errors import RetrievalConfigurationError, RetrievalQueryError


@dataclass(frozen=True)
class QueryEmbedding:
    """One validated query embedding produced by an injected provider."""

    query: str
    vector: EmbeddingVector
    provider: str | None
    model_id: str | None
    returned_model: str
    dimensions: int


def embed_query(
    query: str,
    provider: EmbeddingProvider,
    *,
    config: EmbeddingConfig | None = None,
    expected_provider: str | None = None,
    expected_model: str | None = None,
    expected_returned_model: str | None = None,
    expected_dimensions: int | None = None,
) -> QueryEmbedding:
    """Embed exactly one validated user query using an explicit provider.

    The provider is never created implicitly. Optional expected metadata lets
    callers reject a provider before a request when it clearly targets a
    different provider or model, and validates the returned dimensions and
    returned model against the manifest when supplied.
    """

    if not callable(getattr(provider, "embed", None)):
        raise RetrievalConfigurationError("embedding provider must provide an embed method")
    if config is not None and not isinstance(config, EmbeddingConfig):
        raise RetrievalConfigurationError("embedding config must be an EmbeddingConfig")
    resolved_config = config if config is not None else EmbeddingConfig()

    if not isinstance(query, str):
        raise RetrievalQueryError("query must be a string")
    if not query.strip():
        raise RetrievalQueryError("query must not be empty or whitespace-only")
    if len(query) > resolved_config.max_input_chars:
        raise RetrievalQueryError(
            f"query exceeds max_input_chars ({resolved_config.max_input_chars})",
        )
    if len(query) > resolved_config.max_batch_chars:
        raise RetrievalQueryError(
            f"query exceeds max_batch_chars ({resolved_config.max_batch_chars})",
        )

    provider_name = _optional_metadata(provider, "provider_name", "provider name")
    model_id = _optional_metadata(provider, "model_id", "model ID")
    if (
        expected_provider is not None
        and provider_name is not None
        and provider_name != expected_provider
    ):
        raise RetrievalQueryError("provider does not match the index manifest")
    if expected_model is not None and model_id is not None and model_id != expected_model:
        raise RetrievalQueryError("model does not match the index manifest")

    response = provider.embed((query,))
    if not isinstance(response, EmbeddingBatch):
        raise RetrievalQueryError("provider returned an invalid embedding batch")
    if len(response.vectors) != 1 or response.indexes != (0,):
        raise RetrievalQueryError(
            "provider must return exactly one vector at index 0 for a single query",
        )
    if expected_dimensions is not None and response.dimensions != expected_dimensions:
        raise RetrievalQueryError(
            f"query embedding dimensions {response.dimensions} do not match "
            f"the index dimensions {expected_dimensions}",
        )
    if expected_returned_model is not None and response.returned_model != expected_returned_model:
        raise RetrievalQueryError("returned model does not match the index manifest")

    return QueryEmbedding(
        query=query,
        vector=response.vectors[0],
        provider=provider_name,
        model_id=model_id,
        returned_model=response.returned_model,
        dimensions=response.dimensions,
    )


def _optional_metadata(
    provider: EmbeddingProvider,
    attribute: str,
    label: str,
) -> str | None:
    value = getattr(provider, attribute, None)
    if value is None:
        return None
    if not isinstance(value, str) or not value.strip():
        raise RetrievalConfigurationError(f"provider {label} must be a non-empty string")
    if value != value.strip():
        raise RetrievalConfigurationError(f"provider {label} must not have surrounding whitespace")
    return value
