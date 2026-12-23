"""Provider orchestration and embedding-record mapping."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

from pydantic import ValidationError

from study_agent.chunking.models import Chunk
from study_agent.embeddings.batching import compute_input_sha256, plan_embedding_batches
from study_agent.embeddings.chunk_input import read_embedding_chunks
from study_agent.embeddings.config import EmbeddingConfig
from study_agent.embeddings.errors import (
    EmbeddingConfigurationError,
    EmbeddingError,
    EmbeddingProviderError,
    EmbeddingResponseError,
)
from study_agent.embeddings.models import EmbeddingBatch, EmbeddingRecord
from study_agent.embeddings.provider import EmbeddingProvider
from study_agent.embeddings.version import EMBEDDING_VERSION


def embed_chunks(
    chunks: Sequence[Chunk],
    provider: EmbeddingProvider,
    *,
    config: EmbeddingConfig | None = None,
    requested_model: str | None = None,
    provider_name: str | None = None,
) -> tuple[EmbeddingRecord, ...]:
    """Embed validated chunks and map vectors back to their source metadata.

    Batches are planned deterministically and sent to the injected provider in
    source order. Response vectors are mapped by their response indexes, and
    the returned records preserve the original chunk order.
    """

    batches = plan_embedding_batches(chunks, config=config)
    resolved_model, resolved_provider = _resolve_provider_metadata(
        provider,
        requested_model=requested_model,
        provider_name=provider_name,
    )

    records: list[EmbeddingRecord] = []
    dimensions: int | None = None

    for batch_number, batch_chunks in enumerate(batches, start=1):
        texts = tuple(chunk.text for chunk in batch_chunks)
        response = _call_provider(provider, texts)
        batch = _validate_provider_batch(
            response,
            batch_number=batch_number,
            expected_count=len(batch_chunks),
        )

        if batch.returned_model != resolved_model:
            raise EmbeddingResponseError(
                f"batch {batch_number} returned model does not match requested model",
            )
        if dimensions is None:
            dimensions = batch.dimensions
        elif batch.dimensions != dimensions:
            raise EmbeddingResponseError(
                f"batch {batch_number} dimensions {batch.dimensions} do not match "
                f"previous dimensions {dimensions}",
            )

        vectors_by_index = dict(zip(batch.indexes, batch.vectors, strict=True))
        for position, chunk in enumerate(batch_chunks):
            try:
                record = EmbeddingRecord(
                    embedding_version=EMBEDDING_VERSION,
                    provider=resolved_provider,
                    requested_model=resolved_model,
                    returned_model=batch.returned_model,
                    dimensions=batch.dimensions,
                    chunk_id=chunk.chunk_id,
                    chunk_index=chunk.chunk_index,
                    chunking_version=chunk.chunking_version,
                    source_filename=chunk.source_filename,
                    page_start=chunk.page_start,
                    page_end=chunk.page_end,
                    content_kind=chunk.content_kind,
                    heading_path=chunk.heading_path,
                    overlap_chars=chunk.overlap_chars,
                    chunk_char_count=chunk.char_count,
                    input_chars=len(chunk.text),
                    input_sha256=compute_input_sha256(chunk.text),
                    vector=vectors_by_index[position],
                )
            except ValidationError as exc:
                raise EmbeddingResponseError(
                    f"batch {batch_number} record at position {position} is invalid: "
                    f"{_validation_detail(exc)}",
                ) from exc
            records.append(record)

    return tuple(records)


def embed_chunk_jsonl(
    path: str | Path,
    provider: EmbeddingProvider,
    *,
    config: EmbeddingConfig | None = None,
    requested_model: str | None = None,
    provider_name: str | None = None,
) -> tuple[EmbeddingRecord, ...]:
    """Read a chunk JSONL file and embed its validated chunks in order."""

    chunks = read_embedding_chunks(path)
    return embed_chunks(
        chunks,
        provider,
        config=config,
        requested_model=requested_model,
        provider_name=provider_name,
    )


def _resolve_provider_metadata(
    provider: EmbeddingProvider,
    *,
    requested_model: str | None,
    provider_name: str | None,
) -> tuple[str, str]:
    if not callable(getattr(provider, "embed", None)):
        raise EmbeddingConfigurationError("embedding provider must provide an embed method")

    provider_model = getattr(provider, "model_id", None)
    if provider_model is not None:
        provider_model = _validated_metadata(provider_model, "provider model_id")

    if requested_model is not None:
        resolved_model = _validated_metadata(requested_model, "requested model")
        if provider_model is not None and resolved_model != provider_model:
            raise EmbeddingConfigurationError("requested model must match provider model_id")
    elif provider_model is not None:
        resolved_model = provider_model
    else:
        raise EmbeddingConfigurationError(
            "embedding provider must expose a model_id or requested_model must be supplied",
        )

    provider_provider_name = getattr(provider, "provider_name", None)
    if provider_provider_name is not None:
        provider_provider_name = _validated_metadata(provider_provider_name, "provider name")

    if provider_name is not None:
        explicit_provider_name = _validated_metadata(provider_name, "provider name")
        if provider_provider_name is not None and explicit_provider_name != provider_provider_name:
            raise EmbeddingConfigurationError("provider_name must match provider metadata")
        resolved_provider = explicit_provider_name
    elif provider_provider_name is not None:
        resolved_provider = provider_provider_name
    else:
        raise EmbeddingConfigurationError(
            "embedding provider must expose a provider_name or provider_name must be supplied",
        )
    return resolved_model, resolved_provider


def _validated_metadata(value: object, label: str) -> str:
    if not isinstance(value, str) or not value or value != value.strip():
        raise EmbeddingConfigurationError(
            f"{label} must be a non-empty string without surrounding whitespace",
        )
    if any(
        character.isspace() or ord(character) < 32 or ord(character) == 127 for character in value
    ):
        raise EmbeddingConfigurationError(
            f"{label} must not contain whitespace or control characters",
        )
    return value


def _call_provider(
    provider: EmbeddingProvider,
    texts: tuple[str, ...],
) -> EmbeddingBatch:
    try:
        return provider.embed(texts)
    except EmbeddingError:
        raise
    except Exception as exc:
        raise EmbeddingProviderError(f"provider failure ({type(exc).__name__})") from exc


def _validate_provider_batch(
    response: object,
    *,
    batch_number: int,
    expected_count: int,
) -> EmbeddingBatch:
    if not isinstance(response, EmbeddingBatch):
        raise EmbeddingResponseError(
            f"batch {batch_number} provider response must be an EmbeddingBatch",
        )

    try:
        payload = response.model_dump()
    except Exception as exc:
        raise EmbeddingResponseError(
            f"batch {batch_number} provider response is invalid",
        ) from exc

    try:
        batch = EmbeddingBatch.model_validate(payload)
    except ValidationError as exc:
        raise EmbeddingResponseError(
            f"batch {batch_number} provider response is invalid: {_validation_detail(exc)}",
        ) from exc

    if len(batch.vectors) != expected_count or len(batch.indexes) != expected_count:
        raise EmbeddingResponseError(
            f"batch {batch_number} expected {expected_count} embeddings but received "
            f"{len(batch.vectors)}",
        )
    if set(batch.indexes) != set(range(expected_count)):
        raise EmbeddingResponseError(
            f"batch {batch_number} indexes must cover all {expected_count} batch positions",
        )
    return batch


def _validation_detail(exc: ValidationError) -> str:
    errors = exc.errors()
    if not errors:
        return "validation failed"
    first = errors[0]
    location = ".".join(str(part) for part in first.get("loc", ()))
    message = str(first.get("msg", "validation failed"))
    detail = f"{location}: {message}" if location else message
    cleaned = "".join(character if character.isprintable() else " " for character in detail)
    cleaned = " ".join(cleaned.split())
    if len(cleaned) > 250:
        return cleaned[:250] + "..."
    return cleaned
