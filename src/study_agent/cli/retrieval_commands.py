"""CLI operations for querying a validated local embedding index."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TextIO

from pydantic import ValidationError

from study_agent.embeddings import EmbeddingProvider, load_embedding_index
from study_agent.retrieval import (
    RetrievalConfig,
    RetrievalConfigurationError,
    RetrievalResult,
    RetrievalStatus,
    embed_query,
    retrieve_chunks,
)


@dataclass(frozen=True)
class RetrievalCommands:
    """Retrieval command handlers with an explicit injectable provider."""

    provider: EmbeddingProvider | None
    output: TextIO

    def _write(self, message: str) -> None:
        print(message, file=self.output)

    def query(
        self,
        index_path: Path,
        chunks_jsonl: Path,
        query: str,
        *,
        top_k: int | None = None,
        minimum_similarity: float | None = None,
        max_evidence_count: int | None = None,
    ) -> int:
        """Embed one user query and print ranked evidence from the index."""

        if self.provider is None:
            raise RetrievalConfigurationError(
                "embedding provider is required for retrieval queries",
            )
        config = build_retrieval_config(
            top_k=top_k,
            minimum_similarity=minimum_similarity,
            max_evidence_count=max_evidence_count,
        )
        loaded = load_embedding_index(index_path, chunks_jsonl)
        query_embedding = embed_query(
            query,
            self.provider,
            expected_provider=loaded.manifest.provider,
            expected_model=loaded.manifest.requested_model,
            expected_returned_model=loaded.manifest.returned_model,
            expected_dimensions=loaded.manifest.dimensions,
        )
        result = retrieve_chunks(query_embedding.vector, loaded, config=config)
        self._write_result(result)
        return 0

    def _write_result(self, result: RetrievalResult) -> None:
        self._write(f"Retrieval status: {result.status.value}")
        self._write(f"Query dimensions: {result.query_dimensions}")
        self._write(f"Top k: {result.top_k}")
        self._write(f"Minimum similarity: {result.minimum_similarity}")
        self._write(f"Results: {len(result.results)}")
        if result.status is RetrievalStatus.INSUFFICIENT_EVIDENCE:
            self._write("The query embedding has zero norm; no directional evidence exists.")
            return
        if result.status is RetrievalStatus.NO_RELEVANT_RESULTS:
            self._write("No chunks met the minimum similarity threshold.")
            return
        for position, evidence in enumerate(result.results, start=1):
            heading = " > ".join(evidence.heading_path) if evidence.heading_path else "(none)"
            page_range = (
                f"{evidence.page_start}"
                if evidence.page_start == evidence.page_end
                else f"{evidence.page_start}-{evidence.page_end}"
            )
            self._write(
                f"{position}. score={evidence.score:.6f} chunk_id={evidence.chunk_id} "
                f"source={evidence.source_filename} pages={page_range} "
                f"kind={evidence.content_kind.value} heading={heading}",
            )
            self._write("Evidence text:")
            self._write(evidence.text)


def build_retrieval_config(
    *,
    top_k: int | None,
    minimum_similarity: float | None,
    max_evidence_count: int | None,
) -> RetrievalConfig:
    defaults = RetrievalConfig()
    try:
        return RetrievalConfig(
            top_k=defaults.top_k if top_k is None else top_k,
            minimum_similarity=(
                defaults.minimum_similarity if minimum_similarity is None else minimum_similarity
            ),
            max_evidence_count=(
                defaults.max_evidence_count if max_evidence_count is None else max_evidence_count
            ),
            strategy=defaults.strategy,
        )
    except ValidationError as exc:
        errors = exc.errors()
        detail = str(errors[0].get("msg", "validation failed")) if errors else "validation failed"
        raise RetrievalConfigurationError(detail) from exc
