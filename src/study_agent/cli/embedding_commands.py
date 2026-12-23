"""CLI operations for embedding generation and index inspection."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TextIO

from study_agent.embeddings import (
    EmbeddingConfigurationError,
    EmbeddingProvider,
    EmbeddingRun,
    inspect_embedding_index,
    load_embedding_index,
    run_embedding_pipeline,
)


@dataclass(frozen=True)
class EmbeddingCommands:
    """Embedding command handlers with injectable provider and output streams."""

    provider: EmbeddingProvider | None
    output: TextIO

    def _write(self, message: str) -> None:
        print(message, file=self.output)

    def _write_summary(self, result: EmbeddingRun) -> None:
        self._write("Embedding generation completed.")
        self._write(f"Input: {result.input_path}")
        self._write(f"Output: {result.output_path}")
        self._write(f"Total chunks: {result.total_chunks}")
        self._write(f"Newly embedded chunks: {result.newly_embedded_chunks}")
        self._write(f"Resumed chunks: {result.resumed_chunks}")
        self._write(f"Provider: {result.provider}")
        self._write(f"Requested model: {result.requested_model}")
        self._write(f"Returned model: {result.returned_model}")
        self._write(f"Dimensions: {result.dimensions}")
        self._write(f"Provider requests: {result.request_count}")

    def generate(
        self,
        chunks_jsonl: Path,
        *,
        output_path: Path | None = None,
        resume: bool = False,
    ) -> int:
        """Generate a validated embedding output from a chunks JSONL file."""

        if self.provider is None:
            raise EmbeddingConfigurationError(
                "embedding provider is required for embedding generation",
            )
        result = run_embedding_pipeline(
            chunks_jsonl,
            self.provider,
            output_path=output_path,
            resume=resume,
        )
        self._write_summary(result)
        return 0

    def inspect(self, index_path: Path) -> int:
        """Print validated embedding index and manifest metadata."""

        metadata = inspect_embedding_index(index_path)
        manifest = metadata.manifest
        self._write("Embedding index metadata:")
        self._write(f"Index: {metadata.index_path}")
        self._write(f"Manifest: {metadata.manifest_path}")
        self._write(f"Manifest version: {manifest.manifest_version}")
        self._write(f"Embedding version: {manifest.embedding_version}")
        self._write(f"Provider: {manifest.provider}")
        self._write(f"Requested model: {manifest.requested_model}")
        self._write(f"Returned model: {manifest.returned_model}")
        self._write(f"Dimensions: {manifest.dimensions}")
        self._write(f"Input filename: {manifest.input_filename}")
        self._write(f"Input SHA-256: {manifest.input_sha256}")
        self._write(f"Input chunks: {manifest.input_chunk_count}")
        self._write(f"Embedding records: {metadata.record_count}")
        self._write(f"Chunking version: {manifest.chunking_version}")
        self._write(f"Created at: {manifest.created_at.isoformat()}")
        return 0

    def validate(self, index_path: Path, chunks_jsonl: Path) -> int:
        """Validate an embedding index against its manifest and chunk source."""

        loaded = load_embedding_index(index_path, chunks_jsonl)
        self._write("Embedding index is valid.")
        self._write(f"Index: {loaded.index_path}")
        self._write(f"Manifest: {loaded.manifest_path}")
        self._write(f"Chunk source: {loaded.chunks_path}")
        self._write(f"Provider: {loaded.manifest.provider}")
        self._write(f"Requested model: {loaded.manifest.requested_model}")
        self._write(f"Dimensions: {loaded.manifest.dimensions}")
        self._write(f"Validated chunks: {loaded.chunk_count}")
        self._write(f"Validated records: {loaded.record_count}")
        return 0
