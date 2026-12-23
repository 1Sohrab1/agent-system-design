"""Provider orchestration and embedding-record mapping."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from pydantic import ValidationError

from study_agent.chunking.models import Chunk
from study_agent.embeddings.batching import compute_input_sha256, plan_embedding_batches
from study_agent.embeddings.chunk_input import read_embedding_chunks
from study_agent.embeddings.config import EmbeddingConfig
from study_agent.embeddings.errors import (
    EmbeddingConfigurationError,
    EmbeddingError,
    EmbeddingPersistenceError,
    EmbeddingProviderError,
    EmbeddingResponseError,
    EmbeddingsOutputExistsError,
)
from study_agent.embeddings.models import EmbeddingBatch, EmbeddingRecord
from study_agent.embeddings.persistence import (
    DEFAULT_EMBEDDINGS_DIR,
    EmbeddingCheckpoint,
    checkpoint_path_for,
    default_embeddings_output_path,
    publish_checkpoint,
    read_embedding_records,
)
from study_agent.embeddings.provider import EmbeddingProvider
from study_agent.embeddings.version import EMBEDDING_VERSION


@dataclass(frozen=True)
class EmbeddingRun:
    """Summary of one resumable embedding generation pipeline run."""

    input_path: Path
    output_path: Path
    total_chunks: int
    newly_embedded_chunks: int
    resumed_chunks: int
    request_count: int
    provider: str
    requested_model: str
    returned_model: str
    dimensions: int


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
        batch_records, dimensions = _embed_batch_chunks(
            batch_chunks,
            provider,
            resolved_provider=resolved_provider,
            resolved_model=resolved_model,
            batch_number=batch_number,
            expected_dimensions=dimensions,
        )
        records.extend(batch_records)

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


def run_embedding_pipeline(
    input_path: str | Path,
    provider: EmbeddingProvider,
    *,
    output_path: str | Path | None = None,
    output_dir: str | Path = DEFAULT_EMBEDDINGS_DIR,
    resume: bool = False,
    config: EmbeddingConfig | None = None,
    requested_model: str | None = None,
    provider_name: str | None = None,
) -> EmbeddingRun:
    """Embed a chunk JSONL file into a validated, non-overwriting output.

    A fresh run (``resume=False``) rejects an existing checkpoint and creates
    one exclusively. A resumed run (``resume=True``) requires an existing
    checkpoint and validates that it is a consistent prefix of the current
    input chunks before sending any pending chunks to the provider. Completed
    batches are appended and fsynced individually, so a provider failure keeps
    the last valid checkpoint for later resume. The final checkpoint is
    revalidated for complete, ordered, one-to-one input coverage and published
    atomically without overwriting an existing output.
    """

    chunks = read_embedding_chunks(input_path)
    source_path = Path(input_path)
    destination = (
        Path(output_path)
        if output_path is not None
        else default_embeddings_output_path(source_path, output_dir=output_dir)
    )
    checkpoint_path = checkpoint_path_for(destination)

    if destination.exists() or destination.is_symlink():
        raise EmbeddingsOutputExistsError(destination)
    if resume:
        if not checkpoint_path.exists():
            raise EmbeddingPersistenceError(
                checkpoint_path,
                "checkpoint does not exist; cannot resume",
            )
    elif checkpoint_path.exists() or checkpoint_path.is_symlink():
        raise EmbeddingPersistenceError(
            checkpoint_path,
            "checkpoint already exists; cannot start a new run",
        )

    resolved_model, resolved_provider = _resolve_provider_metadata(
        provider,
        requested_model=requested_model,
        provider_name=provider_name,
    )

    if resume:
        existing_records = read_embedding_records(checkpoint_path)
        existing_dimensions = _validate_checkpoint_records(
            existing_records,
            chunks,
            checkpoint_path=checkpoint_path,
            resolved_provider=resolved_provider,
            resolved_model=resolved_model,
        )
        existing_ids = {record.chunk_id for record in existing_records}
        pending_chunks = tuple(chunk for chunk in chunks if chunk.chunk_id not in existing_ids)
    else:
        existing_records = ()
        existing_dimensions = None
        pending_chunks = chunks

    batches = plan_embedding_batches(pending_chunks, config=config) if pending_chunks else ()
    dimensions = existing_dimensions
    request_count = 0
    newly_embedded_chunks = 0

    checkpoint_context = (
        EmbeddingCheckpoint.open(checkpoint_path)
        if resume
        else EmbeddingCheckpoint.create(checkpoint_path)
    )
    with checkpoint_context as writer:
        for batch_chunks in batches:
            batch_number = request_count + 1
            batch_records, batch_dimensions = _embed_batch_chunks(
                batch_chunks,
                provider,
                resolved_provider=resolved_provider,
                resolved_model=resolved_model,
                batch_number=batch_number,
                expected_dimensions=dimensions,
            )
            writer.append_batch(batch_records)
            request_count += 1
            newly_embedded_chunks += len(batch_records)
            dimensions = batch_dimensions

    final_records = read_embedding_records(checkpoint_path)
    final_dimensions = _validate_complete_checkpoint_records(
        final_records,
        chunks,
        checkpoint_path=checkpoint_path,
        resolved_provider=resolved_provider,
        resolved_model=resolved_model,
    )
    published_path = publish_checkpoint(checkpoint_path, destination)
    return EmbeddingRun(
        input_path=source_path,
        output_path=published_path,
        total_chunks=len(chunks),
        newly_embedded_chunks=newly_embedded_chunks,
        resumed_chunks=len(existing_records),
        request_count=request_count,
        provider=resolved_provider,
        requested_model=resolved_model,
        returned_model=final_records[0].returned_model,
        dimensions=final_dimensions,
    )


def _embed_batch_chunks(
    batch_chunks: tuple[Chunk, ...],
    provider: EmbeddingProvider,
    *,
    resolved_provider: str,
    resolved_model: str,
    batch_number: int,
    expected_dimensions: int | None,
) -> tuple[tuple[EmbeddingRecord, ...], int]:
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
    if expected_dimensions is None:
        dimensions = batch.dimensions
    elif batch.dimensions != expected_dimensions:
        raise EmbeddingResponseError(
            f"batch {batch_number} dimensions {batch.dimensions} do not match "
            f"previous dimensions {expected_dimensions}",
        )
    else:
        dimensions = expected_dimensions

    vectors_by_index = dict(zip(batch.indexes, batch.vectors, strict=True))
    records: list[EmbeddingRecord] = []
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
    return tuple(records), dimensions


def _validate_checkpoint_records(
    records: Sequence[EmbeddingRecord],
    chunks: Sequence[Chunk],
    *,
    checkpoint_path: Path,
    resolved_provider: str,
    resolved_model: str,
) -> int | None:
    chunks_by_id = {chunk.chunk_id: chunk for chunk in chunks}
    seen_ids: set[str] = set()
    dimensions: int | None = None

    for position, record in enumerate(records):
        if record.chunk_id in seen_ids:
            raise EmbeddingPersistenceError(
                checkpoint_path,
                f"record {position + 1} has a duplicate chunk_id",
            )
        seen_ids.add(record.chunk_id)
        chunk = chunks_by_id.get(record.chunk_id)
        if chunk is None:
            raise EmbeddingPersistenceError(
                checkpoint_path,
                f"record {position + 1} references a chunk_id not present in the input",
            )
        if position >= len(chunks) or chunks[position].chunk_id != record.chunk_id:
            raise EmbeddingPersistenceError(
                checkpoint_path,
                "checkpoint records must form a prefix of the input chunks in order",
            )
        _validate_record_against_chunk(
            record,
            chunk,
            checkpoint_path=checkpoint_path,
            resolved_provider=resolved_provider,
            resolved_model=resolved_model,
        )
        if dimensions is None:
            dimensions = record.dimensions
        elif record.dimensions != dimensions:
            raise EmbeddingPersistenceError(
                checkpoint_path,
                "checkpoint records have inconsistent dimensions",
            )
    return dimensions


def _validate_complete_checkpoint_records(
    records: Sequence[EmbeddingRecord],
    chunks: Sequence[Chunk],
    *,
    checkpoint_path: Path,
    resolved_provider: str,
    resolved_model: str,
) -> int:
    dimensions = _validate_checkpoint_records(
        records,
        chunks,
        checkpoint_path=checkpoint_path,
        resolved_provider=resolved_provider,
        resolved_model=resolved_model,
    )
    if len(records) != len(chunks):
        raise EmbeddingPersistenceError(
            checkpoint_path,
            "checkpoint must contain exactly one embedding record for every input chunk",
        )
    if dimensions is None:
        raise EmbeddingPersistenceError(
            checkpoint_path,
            "checkpoint contains no embedding records",
        )
    return dimensions


def _validate_record_against_chunk(
    record: EmbeddingRecord,
    chunk: Chunk,
    *,
    checkpoint_path: Path,
    resolved_provider: str,
    resolved_model: str,
) -> None:
    checks: tuple[tuple[str, object, object], ...] = (
        ("embedding_version", record.embedding_version, EMBEDDING_VERSION),
        ("provider", record.provider, resolved_provider),
        ("requested_model", record.requested_model, resolved_model),
        ("returned_model", record.returned_model, resolved_model),
        ("chunk_index", record.chunk_index, chunk.chunk_index),
        ("chunking_version", record.chunking_version, chunk.chunking_version),
        ("source_filename", record.source_filename, chunk.source_filename),
        ("page_start", record.page_start, chunk.page_start),
        ("page_end", record.page_end, chunk.page_end),
        ("content_kind", record.content_kind, chunk.content_kind),
        ("heading_path", record.heading_path, chunk.heading_path),
        ("overlap_chars", record.overlap_chars, chunk.overlap_chars),
        ("chunk_char_count", record.chunk_char_count, chunk.char_count),
        ("input_chars", record.input_chars, len(chunk.text)),
        ("input_sha256", record.input_sha256, compute_input_sha256(chunk.text)),
    )
    for field_name, actual, expected in checks:
        if actual == expected:
            continue
        if field_name == "embedding_version":
            detail = f"record for chunk {chunk.chunk_index} has an unsupported embedding_version"
        else:
            detail = f"record for chunk {chunk.chunk_index} has a mismatched {field_name}"
        raise EmbeddingPersistenceError(checkpoint_path, detail)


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
