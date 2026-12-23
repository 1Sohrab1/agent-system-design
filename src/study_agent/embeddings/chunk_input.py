"""Read and validate chunk JSONL input for the embedding pipeline."""

from __future__ import annotations

import hashlib
import stat
from dataclasses import dataclass
from pathlib import Path

from study_agent.chunking import (
    Chunk,
    ChunkingError,
    ChunkingInputError,
    parse_chunks_jsonl,
)
from study_agent.embeddings.errors import EmbeddingInputError

_INVALID_PATH = Path("<invalid-path>")


@dataclass(frozen=True)
class EmbeddingChunkSnapshot:
    """One validated byte snapshot of a chunk JSONL input file.

    ``chunks`` were parsed from exactly the bytes whose SHA-256 is stored in
    ``input_sha256``. Later changes to ``path`` cannot alter this snapshot.
    """

    path: Path
    chunks: tuple[Chunk, ...]
    input_sha256: str


def read_embedding_chunks(path: str | Path) -> tuple[Chunk, ...]:
    """Read and validate a chunk JSONL file without changing it.

    The file must exist and be a regular file. JSONL parsing and chunk
    validation are delegated to :func:`study_agent.chunking.parse_chunks_jsonl`,
    and all failures are exposed as :class:`EmbeddingInputError`.
    """

    return read_embedding_chunk_snapshot(path).chunks


def read_embedding_chunk_snapshot(path: str | Path) -> EmbeddingChunkSnapshot:
    """Read, hash, and parse a chunk JSONL file from one byte snapshot.

    Parsing and SHA-256 calculation use the same bytes, so the returned
    ``input_sha256`` always identifies the exact input content represented by
    the returned chunks.
    """

    input_path = _inspect_chunk_input_path(path)
    try:
        payload = _read_snapshot_bytes(input_path)
        digest = hashlib.sha256(payload).hexdigest()
        chunks = parse_chunks_jsonl(payload, source_path=input_path)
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
    return EmbeddingChunkSnapshot(
        path=input_path,
        chunks=chunks,
        input_sha256=digest,
    )


def verify_embedding_chunk_snapshot(snapshot: EmbeddingChunkSnapshot) -> None:
    """Confirm an input path still contains the snapshotted bytes unchanged."""

    if not isinstance(snapshot, EmbeddingChunkSnapshot):
        raise EmbeddingInputError(_INVALID_PATH, "chunk input snapshot is invalid")
    try:
        payload = snapshot.path.read_bytes()
    except OSError as exc:
        raise EmbeddingInputError(
            snapshot.path,
            f"chunk input could not be re-read ({type(exc).__name__})",
        ) from exc
    if hashlib.sha256(payload).hexdigest() != snapshot.input_sha256:
        raise EmbeddingInputError(
            snapshot.path,
            "chunk input changed during embedding; refusing to publish an inconsistent index",
        )


def _inspect_chunk_input_path(path: str | Path) -> Path:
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
    return input_path


def _read_snapshot_bytes(input_path: Path) -> bytes:
    try:
        return input_path.read_bytes()
    except OSError as exc:
        raise ChunkingInputError(input_path, str(exc)) from exc
