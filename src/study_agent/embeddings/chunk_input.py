"""Read and validate chunk JSONL input for the embedding pipeline."""

from __future__ import annotations

import stat
from pathlib import Path

from study_agent.chunking import Chunk, ChunkingError, ChunkingInputError, read_chunks
from study_agent.embeddings.errors import EmbeddingInputError

_INVALID_PATH = Path("<invalid-path>")


def read_embedding_chunks(path: str | Path) -> tuple[Chunk, ...]:
    """Read and validate a chunk JSONL file without changing it.

    The file must exist and be a regular file. JSONL parsing and chunk
    validation are delegated to :func:`study_agent.chunking.read_chunks`, and
    all failures are exposed as :class:`EmbeddingInputError`.
    """

    try:
        input_path = Path(path)
    except TypeError as exc:
        raise EmbeddingInputError(
            _INVALID_PATH,
            "chunk input path must be a string or Path",
        ) from exc

    try:
        path_stat = input_path.stat()
    except FileNotFoundError as exc:
        raise EmbeddingInputError(
            input_path,
            "chunk file does not exist; prepare it with the chunking pipeline first",
        ) from exc
    except ValueError as exc:
        raise EmbeddingInputError(input_path, "chunk input path is invalid") from exc
    except OSError as exc:
        raise EmbeddingInputError(
            input_path,
            f"cannot inspect chunk input path ({type(exc).__name__})",
        ) from exc

    if stat.S_ISDIR(path_stat.st_mode):
        raise EmbeddingInputError(input_path, "chunk input path is a directory, not a file")
    if not stat.S_ISREG(path_stat.st_mode):
        raise EmbeddingInputError(input_path, "chunk input path is not a regular file")

    try:
        return read_chunks(input_path)
    except ChunkingInputError as exc:
        cause = exc.__cause__
        if isinstance(cause, UnicodeError):
            detail = "chunk input is not valid UTF-8"
        elif isinstance(cause, OSError):
            detail = f"chunk input could not be read ({type(cause).__name__})"
        else:
            detail = exc.detail
        raise EmbeddingInputError(input_path, detail) from exc
    except UnicodeError as exc:
        raise EmbeddingInputError(input_path, "chunk input is not valid UTF-8") from exc
    except ChunkingError as exc:
        raise EmbeddingInputError(input_path, "chunk input could not be read") from exc
