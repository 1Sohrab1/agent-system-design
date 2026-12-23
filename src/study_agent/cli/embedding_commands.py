"""CLI operations for generating embedding indexes."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TextIO

from study_agent.embeddings import EmbeddingProvider, EmbeddingRun, run_embedding_pipeline


@dataclass(frozen=True)
class EmbeddingCommands:
    """Embedding command handlers with injectable provider and output streams."""

    provider: EmbeddingProvider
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

        result = run_embedding_pipeline(
            chunks_jsonl,
            self.provider,
            output_path=output_path,
            resume=resume,
        )
        self._write_summary(result)
        return 0
