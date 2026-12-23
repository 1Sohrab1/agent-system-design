"""Deterministic local retrieval over a validated embedding index.

Retrieval is intentionally local and evidence-only: it scores persisted
embedding vectors, joins records to validated source chunks, and returns exact
chunk text plus provenance. It never calls an LLM or fabricates evidence.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field, FiniteFloat, StrictInt, StrictStr

from study_agent.chunking.models import Chunk, ChunkContentKind
from study_agent.embeddings.errors import (
    EmbeddingIndexIncompatibleError,
    EmbeddingIndexValidationError,
)
from study_agent.embeddings.loader import LoadedEmbeddingIndex
from study_agent.embeddings.manifest import (
    record_chunk_provenance_mismatches,
    record_metadata_mismatches,
)
from study_agent.embeddings.models import EmbeddingRecord
from study_agent.embeddings.version import EMBEDDING_VERSION
from study_agent.retrieval.config import RetrievalConfig, RetrievalStrategy
from study_agent.retrieval.errors import (
    RetrievalConfigurationError,
    RetrievalValidationError,
    VectorDimensionMismatchError,
)
from study_agent.retrieval.similarity import (
    VectorInput,
    cosine_similarity,
    is_zero_vector,
    validate_embedding_vector,
)

_SHA256_PATTERN = r"^[0-9a-f]{64}$"


class RetrievalStatus(StrEnum):
    """Outcome of one retrieval request."""

    SUCCESS = "success"
    NO_RELEVANT_RESULTS = "no_relevant_results"
    INSUFFICIENT_EVIDENCE = "insufficient_evidence"


class RetrievedEvidence(BaseModel):
    """One ranked evidence chunk with exact source text and provenance."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    chunk_id: StrictStr = Field(pattern=_SHA256_PATTERN)
    score: FiniteFloat = Field(ge=-1.0, le=1.0)
    chunk_index: StrictInt = Field(ge=0)
    source_filename: StrictStr = Field(min_length=1)
    page_start: StrictInt = Field(ge=1)
    page_end: StrictInt = Field(ge=1)
    content_kind: ChunkContentKind
    heading_path: tuple[str, ...]
    overlap_chars: StrictInt = Field(ge=0)
    char_count: StrictInt = Field(ge=1)
    text: StrictStr = Field(min_length=1)


@dataclass(frozen=True)
class RetrievalResult:
    """Typed retrieval outcome distinguishing evidence, absence, and insufficiency."""

    status: RetrievalStatus
    results: tuple[RetrievedEvidence, ...]
    query_dimensions: int
    top_k: int
    minimum_similarity: float

    @property
    def has_evidence(self) -> bool:
        """Return whether retrieval produced at least one evidence chunk."""

        return bool(self.results)


def retrieve_chunks(
    query_embedding: VectorInput,
    index: LoadedEmbeddingIndex,
    *,
    config: RetrievalConfig | None = None,
    top_k: int | None = None,
    minimum_similarity: float | None = None,
) -> RetrievalResult:
    """Retrieve ranked evidence chunks for a query embedding.

    The validated index's records are identity-mapped to its validated chunks
    and checked for missing, duplicate, or incompatible identities before any
    scoring. Results are filtered by the inclusive minimum similarity and
    ranked deterministically by descending score, then ``chunk_index``, then
    ``chunk_id``. No chunk text is loaded from the embedding index itself.
    """

    if not isinstance(index, LoadedEmbeddingIndex):
        raise RetrievalValidationError("index must be a LoadedEmbeddingIndex")
    resolved_config = _resolve_config(config)
    resolved_top_k = _resolve_top_k(top_k, resolved_config)
    resolved_minimum = _resolve_minimum_similarity(
        minimum_similarity,
        resolved_config,
    )
    if resolved_config.strategy is not RetrievalStrategy.COSINE:
        raise RetrievalConfigurationError(
            f"unsupported retrieval strategy {resolved_config.strategy!r}",
        )

    record_chunk_pairs = _validate_and_map_index(index)
    query_vector = validate_embedding_vector(query_embedding)
    expected_dimensions = index.manifest.dimensions
    if len(query_vector.root) != expected_dimensions:
        raise VectorDimensionMismatchError(
            expected=expected_dimensions,
            actual=len(query_vector.root),
        )

    if is_zero_vector(query_vector):
        return RetrievalResult(
            status=RetrievalStatus.INSUFFICIENT_EVIDENCE,
            results=(),
            query_dimensions=len(query_vector.root),
            top_k=resolved_top_k,
            minimum_similarity=resolved_minimum,
        )

    scored: list[tuple[float, Chunk]] = []
    for record, chunk in record_chunk_pairs:
        score = cosine_similarity(query_vector, record.vector)
        if score >= resolved_minimum:
            scored.append((score, chunk))

    scored.sort(key=lambda item: (-item[0], item[1].chunk_index, item[1].chunk_id))
    selected = scored[:resolved_top_k]
    evidence = tuple(_evidence_from_chunk(score, chunk) for score, chunk in selected)
    status = RetrievalStatus.SUCCESS if evidence else RetrievalStatus.NO_RELEVANT_RESULTS
    return RetrievalResult(
        status=status,
        results=evidence,
        query_dimensions=len(query_vector.root),
        top_k=resolved_top_k,
        minimum_similarity=resolved_minimum,
    )


def _resolve_config(config: RetrievalConfig | None) -> RetrievalConfig:
    if config is None:
        return RetrievalConfig()
    if not isinstance(config, RetrievalConfig):
        raise RetrievalConfigurationError("retrieval config must be a RetrievalConfig")
    return config


def _resolve_top_k(top_k: int | None, config: RetrievalConfig) -> int:
    value = config.top_k if top_k is None else top_k
    if isinstance(value, bool) or not isinstance(value, int):
        raise RetrievalConfigurationError("top_k must be an integer")
    if value < 1:
        raise RetrievalConfigurationError("top_k must be at least 1")
    if value > config.max_evidence_count:
        raise RetrievalConfigurationError(
            f"top_k must not exceed max_evidence_count ({config.max_evidence_count})",
        )
    return value


def _resolve_minimum_similarity(
    minimum_similarity: float | None,
    config: RetrievalConfig,
) -> float:
    value = config.minimum_similarity if minimum_similarity is None else minimum_similarity
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise RetrievalConfigurationError("minimum_similarity must be a finite number")
    numeric = float(value)
    if not math.isfinite(numeric):
        raise RetrievalConfigurationError("minimum_similarity must be finite")
    if numeric < -1.0 or numeric > 1.0:
        raise RetrievalConfigurationError("minimum_similarity must be between -1.0 and 1.0")
    return numeric


def _validate_and_map_index(
    index: LoadedEmbeddingIndex,
) -> tuple[tuple[EmbeddingRecord, Chunk], ...]:
    if not isinstance(index.manifest.dimensions, int) or index.manifest.dimensions < 1:
        raise RetrievalValidationError("index manifest dimensions must be positive")
    if not index.records or not index.chunks:
        raise RetrievalValidationError("index must contain records and source chunks")
    chunks_by_id: dict[str, Chunk] = {}
    for chunk in index.chunks:
        if chunk.chunk_id in chunks_by_id:
            raise EmbeddingIndexValidationError(
                index.index_path,
                "source chunks contain duplicate chunk_id values",
            )
        chunks_by_id[chunk.chunk_id] = chunk

    seen_record_ids: set[str] = set()
    mismatches: list[str] = []

    def add(issue: str) -> None:
        if issue not in mismatches:
            mismatches.append(issue)

    if index.manifest.embedding_version != EMBEDDING_VERSION:
        add("embedding_version mismatch")
    if index.manifest.record_count != len(index.records):
        add("record_count mismatch")
    if index.manifest.input_chunk_count != len(index.chunks):
        add("input_chunk_count mismatch")
    if len(index.records) != len(index.chunks):
        add("record_count mismatch")
    if any(chunk.chunking_version != index.manifest.chunking_version for chunk in index.chunks):
        add("chunking_version mismatch")
    for issue in record_metadata_mismatches(index.manifest, index.records):
        add(issue)

    pairs: list[tuple[EmbeddingRecord, Chunk]] = []
    for record in index.records:
        if record.chunk_id in seen_record_ids:
            raise EmbeddingIndexValidationError(
                index.index_path,
                "embedding records contain duplicate chunk_id values",
            )
        seen_record_ids.add(record.chunk_id)
        mapped_chunk = chunks_by_id.get(record.chunk_id)
        if mapped_chunk is None:
            add("index record chunk_id mismatch")
            continue
        for field_name in record_chunk_provenance_mismatches(record, mapped_chunk):
            add(f"index record {field_name} mismatch")
        pairs.append((record, mapped_chunk))

    if len(seen_record_ids) != len(chunks_by_id):
        add("index record chunk_id mismatch")
    if mismatches:
        raise EmbeddingIndexIncompatibleError(tuple(mismatches))
    return tuple(pairs)


def _evidence_from_chunk(score: float, chunk: Chunk) -> RetrievedEvidence:
    return RetrievedEvidence(
        chunk_id=chunk.chunk_id,
        score=max(-1.0, min(1.0, score)),
        chunk_index=chunk.chunk_index,
        source_filename=chunk.source_filename,
        page_start=chunk.page_start,
        page_end=chunk.page_end,
        content_kind=chunk.content_kind,
        heading_path=chunk.heading_path,
        overlap_chars=chunk.overlap_chars,
        char_count=chunk.char_count,
        text=chunk.text,
    )
