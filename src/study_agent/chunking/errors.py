"""Public exceptions raised by the text-chunking API."""

from __future__ import annotations

from pathlib import Path


class ChunkingError(Exception):
    """Base class for all text-chunking failures."""


class ChunkingInputError(ChunkingError):
    """Raised when cleaned input cannot be read or is invalid for chunking."""

    def __init__(self, path: Path, detail: str) -> None:
        self.path = path
        self.detail = detail
        super().__init__(f"Cannot chunk input '{path}': {detail}.")


class ChunksOutputExistsError(ChunkingError):
    """Raised when the chunk output already exists."""

    def __init__(self, path: Path) -> None:
        self.path = path
        super().__init__(f"Chunk output already exists: {path}. Remove or rename it first.")


class ChunksOutputPathError(ChunkingError):
    """Raised when a chunk output path escapes the allowed directory."""

    def __init__(self, path: Path, output_dir: Path) -> None:
        self.path = path
        self.output_dir = output_dir
        super().__init__(f"Chunk output path '{path}' must be inside '{output_dir}'.")
