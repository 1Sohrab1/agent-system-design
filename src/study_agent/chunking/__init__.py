"""Deterministic, structure-aware character-bounded text chunking."""

from study_agent.chunking.errors import (
    ChunkingError,
    ChunkingInputError,
    ChunksOutputExistsError,
    ChunksOutputPathError,
)
from study_agent.chunking.models import (
    Chunk,
    ChunkContentKind,
    ChunkingConfig,
    ChunkingStatistics,
    ChunkingWarning,
    ChunkSourcePage,
)
from study_agent.chunking.pipeline import (
    DEFAULT_PROCESSED_DIR,
    ChunkingResult,
    ChunkingRun,
    chunk_jsonl,
    chunk_pages,
    default_chunks_output_path,
    parse_chunks_jsonl,
    read_chunks,
    summarize,
    write_chunks,
)

__all__ = [
    "DEFAULT_PROCESSED_DIR",
    "Chunk",
    "ChunkContentKind",
    "ChunkSourcePage",
    "ChunkingConfig",
    "ChunkingError",
    "ChunkingInputError",
    "ChunkingResult",
    "ChunkingRun",
    "ChunkingStatistics",
    "ChunkingWarning",
    "ChunksOutputExistsError",
    "ChunksOutputPathError",
    "chunk_jsonl",
    "chunk_pages",
    "default_chunks_output_path",
    "parse_chunks_jsonl",
    "read_chunks",
    "summarize",
    "write_chunks",
]
