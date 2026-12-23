"""Strict JSONL checkpoint persistence for embedding records.

A checkpoint is an append-only UTF-8 JSONL file beside its final output. Use
:meth:`EmbeddingCheckpoint.create` for exclusive creation or
:meth:`EmbeddingCheckpoint.open` to resume an existing valid checkpoint. Each
successful :meth:`EmbeddingCheckpoint.append_batch` call writes one complete
batch, flushes, and fsyncs it. :func:`publish_checkpoint` validates the
checkpoint and publishes it without overwriting an existing output.
"""

from __future__ import annotations

import contextlib
import os
import stat
from collections.abc import Sequence
from pathlib import Path
from types import TracebackType
from typing import Self

from pydantic import ValidationError

from study_agent.embeddings.errors import (
    EmbeddingPersistenceError,
    EmbeddingsOutputExistsError,
)
from study_agent.embeddings.models import EmbeddingRecord

_PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_EMBEDDINGS_DIR = _PROJECT_ROOT / "data" / "indexes"
_INVALID_PATH = Path("<embedding-persistence>")


def default_embeddings_output_path(
    input_chunks_path: str | Path,
    *,
    output_dir: str | Path = DEFAULT_EMBEDDINGS_DIR,
) -> Path:
    """Return the deterministic embeddings JSONL path for a chunks file.

    ``book.chunks.jsonl`` maps to ``<output_dir>/book.embeddings.jsonl``.
    Other JSONL inputs map from their filename stem. No files or directories
    are created by this helper.
    """

    source_path = Path(input_chunks_path)
    filename = source_path.name
    if filename.endswith(".chunks.jsonl"):
        stem = filename[: -len(".chunks.jsonl")]
    elif filename.endswith(".jsonl"):
        stem = filename[: -len(".jsonl")]
    else:
        stem = source_path.stem
    if not stem:
        raise ValueError("input chunks path must include a filename stem")
    return Path(output_dir) / f"{stem}.embeddings.jsonl"


def checkpoint_path_for(output_path: str | Path) -> Path:
    """Return the sibling ``.partial`` checkpoint path for an output path."""

    destination = Path(output_path)
    if not destination.name:
        raise ValueError("embedding output path must include a filename")
    return destination.with_name(f"{destination.name}.partial")


def read_embedding_records(path: str | Path) -> tuple[EmbeddingRecord, ...]:
    """Read and strictly validate a persisted embedding JSONL file.

    Every line must be one complete JSON object that validates as
    :class:`EmbeddingRecord`. Blank lines, malformed or incomplete lines,
    non-UTF-8 input, and duplicate ``chunk_id`` values are rejected. File
    order is preserved, and an empty file returns an empty tuple.
    """

    file_path = _inspect_regular_file(path)
    records: list[EmbeddingRecord] = []
    seen_chunk_ids: set[str] = set()

    try:
        with file_path.open("r", encoding="utf-8", newline="") as handle:
            for line_number, line in enumerate(handle, start=1):
                payload = line[:-1] if line.endswith("\n") else line
                if payload.endswith("\r"):
                    payload = payload[:-1]
                if not payload.strip():
                    raise EmbeddingPersistenceError(
                        file_path,
                        f"line {line_number} is blank",
                    )
                try:
                    record = EmbeddingRecord.model_validate_json(payload)
                except ValidationError as exc:
                    raise EmbeddingPersistenceError(
                        file_path,
                        f"line {line_number} is not a valid embedding record",
                    ) from exc
                if record.chunk_id in seen_chunk_ids:
                    raise EmbeddingPersistenceError(
                        file_path,
                        f"line {line_number} has a duplicate chunk_id",
                    )
                seen_chunk_ids.add(record.chunk_id)
                records.append(record)
    except UnicodeDecodeError as exc:
        raise EmbeddingPersistenceError(
            file_path,
            "embedding records file is not valid UTF-8",
        ) from exc
    except OSError as exc:
        raise EmbeddingPersistenceError(
            file_path,
            f"cannot read embedding records ({type(exc).__name__})",
        ) from exc
    return tuple(records)


class EmbeddingCheckpoint:
    """Append-only writer for one validated embedding JSONL checkpoint.

    ``create`` rejects an existing path without modifying it. ``open``
    validates the entire existing checkpoint before appending and never
    repairs or truncates invalid content. ``append_batch`` validates and
    serializes the full batch before writing, then flushes and fsyncs; if the
    write fails, newly written bytes are rolled back when possible. Use the
    object as a context manager or call ``close`` explicitly. Final publication
    is a separate operation through :func:`publish_checkpoint`.
    """

    def __init__(
        self,
        path: Path,
        descriptor: int,
        *,
        seen_chunk_ids: set[str] | None = None,
    ) -> None:
        self._path = path
        self._descriptor: int | None = descriptor
        self._chunk_ids: set[str] = set() if seen_chunk_ids is None else seen_chunk_ids

    @property
    def path(self) -> Path:
        """Return the checkpoint path."""

        return self._path

    @classmethod
    def create(cls, path: str | Path) -> Self:
        """Exclusively create a new empty checkpoint."""

        checkpoint_path = _coerce_path(path)
        if not checkpoint_path.name:
            raise EmbeddingPersistenceError(
                checkpoint_path,
                "checkpoint path must include a filename",
            )
        try:
            checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        except (OSError, ValueError) as exc:
            raise EmbeddingPersistenceError(
                checkpoint_path,
                f"cannot create checkpoint directory ({type(exc).__name__})",
            ) from exc
        try:
            descriptor = os.open(
                checkpoint_path,
                os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_APPEND,
                0o644,
            )
        except FileExistsError as exc:
            raise EmbeddingPersistenceError(
                checkpoint_path,
                "checkpoint already exists",
            ) from exc
        except (OSError, ValueError) as exc:
            raise EmbeddingPersistenceError(
                checkpoint_path,
                f"cannot create checkpoint ({type(exc).__name__})",
            ) from exc
        return cls(checkpoint_path, descriptor)

    @classmethod
    def open(cls, path: str | Path) -> Self:
        """Reopen an existing valid checkpoint for append or resume."""

        checkpoint_path = _inspect_regular_file(path)
        records = read_embedding_records(checkpoint_path)
        if records and not _ends_with_newline(checkpoint_path):
            raise EmbeddingPersistenceError(
                checkpoint_path,
                "checkpoint must end with a newline before resuming",
            )
        try:
            descriptor = os.open(checkpoint_path, os.O_WRONLY | os.O_APPEND)
        except FileNotFoundError as exc:
            raise EmbeddingPersistenceError(
                checkpoint_path,
                "checkpoint does not exist",
            ) from exc
        except (OSError, ValueError) as exc:
            raise EmbeddingPersistenceError(
                checkpoint_path,
                f"cannot open checkpoint ({type(exc).__name__})",
            ) from exc
        return cls(
            checkpoint_path,
            descriptor,
            seen_chunk_ids={record.chunk_id for record in records},
        )

    def append_batch(self, records: Sequence[EmbeddingRecord]) -> None:
        """Append one complete batch of validated records in order.

        The batch must be non-empty. Validation and serialization happen
        before any bytes are written. On success the checkpoint is flushed and
        fsynced. On failure, prior checkpoint contents are preserved when
        rollback is possible.
        """

        descriptor = self._require_open()
        batch = tuple(records)
        if not batch:
            raise EmbeddingPersistenceError(
                self._path,
                "record batch must contain at least one embedding record",
            )

        validated: list[EmbeddingRecord] = []
        for record in batch:
            if not isinstance(record, EmbeddingRecord):
                raise EmbeddingPersistenceError(
                    self._path,
                    "record batch contains an invalid embedding record",
                )
            try:
                validated.append(EmbeddingRecord.model_validate(record.model_dump()))
            except Exception as exc:
                raise EmbeddingPersistenceError(
                    self._path,
                    "record batch contains an invalid embedding record",
                ) from exc

        batch_chunk_ids: set[str] = set()
        for record in validated:
            if record.chunk_id in self._chunk_ids or record.chunk_id in batch_chunk_ids:
                raise EmbeddingPersistenceError(
                    self._path,
                    "record batch contains a duplicate chunk_id",
                )
            batch_chunk_ids.add(record.chunk_id)

        try:
            payload = "".join(record.model_dump_json() + "\n" for record in validated).encode(
                "utf-8"
            )
        except Exception as exc:
            raise EmbeddingPersistenceError(
                self._path,
                "embedding records could not be serialized",
            ) from exc

        try:
            original_size = os.fstat(descriptor).st_size
        except OSError as exc:
            raise EmbeddingPersistenceError(
                self._path,
                f"cannot inspect checkpoint before append ({type(exc).__name__})",
            ) from exc

        try:
            _write_all(descriptor, payload)
            os.fsync(descriptor)
        except BaseException as exc:
            _rollback(descriptor, original_size)
            if isinstance(exc, OSError):
                raise EmbeddingPersistenceError(
                    self._path,
                    f"cannot append embedding records ({type(exc).__name__})",
                ) from exc
            raise
        self._chunk_ids.update(batch_chunk_ids)

    def close(self) -> None:
        """Close the checkpoint descriptor; repeated calls are harmless."""

        if self._descriptor is None:
            return
        descriptor = self._descriptor
        self._descriptor = None
        try:
            os.close(descriptor)
        except OSError as exc:
            raise EmbeddingPersistenceError(
                self._path,
                f"cannot close checkpoint ({type(exc).__name__})",
            ) from exc

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        if exc_type is None:
            self.close()
            return
        with contextlib.suppress(EmbeddingPersistenceError):
            self.close()

    def _require_open(self) -> int:
        if self._descriptor is None:
            raise EmbeddingPersistenceError(self._path, "checkpoint is closed")
        return self._descriptor


def publish_checkpoint(
    checkpoint_path: str | Path,
    output_path: str | Path,
) -> Path:
    """Validate and atomically publish a checkpoint without overwriting.

    The checkpoint and output must share a directory. The checkpoint is fully
    validated first, then hard-linked to the output path. If the output already
    exists, :class:`EmbeddingsOutputExistsError` is raised and the checkpoint
    remains untouched. The checkpoint is removed only after publication
    succeeds, and the parent directory is synchronized where supported.
    """

    checkpoint = _coerce_path(checkpoint_path)
    destination = _coerce_path(output_path)
    if not destination.name:
        raise EmbeddingPersistenceError(
            destination,
            "output path must include a filename",
        )
    try:
        same_directory = checkpoint.parent.resolve(strict=False) == destination.parent.resolve(
            strict=False
        )
    except (OSError, RuntimeError) as exc:
        raise EmbeddingPersistenceError(
            destination,
            f"cannot validate output directory ({type(exc).__name__})",
        ) from exc
    if not same_directory:
        raise EmbeddingPersistenceError(
            destination,
            "checkpoint and final output must be in the same directory",
        )

    records = read_embedding_records(checkpoint)
    if not records:
        raise EmbeddingPersistenceError(
            checkpoint,
            "checkpoint contains no embedding records",
        )

    try:
        os.link(checkpoint, destination)
    except FileExistsError as exc:
        raise EmbeddingsOutputExistsError(destination) from exc
    except OSError as exc:
        raise EmbeddingPersistenceError(
            destination,
            f"cannot publish embedding output ({type(exc).__name__})",
        ) from exc

    _fsync_directory(destination.parent)
    try:
        os.unlink(checkpoint)
    except OSError as exc:
        raise EmbeddingPersistenceError(
            checkpoint,
            f"published output but could not remove checkpoint ({type(exc).__name__})",
        ) from exc
    _fsync_directory(destination.parent)
    return destination


def _ends_with_newline(path: Path) -> bool:
    try:
        with path.open("rb") as handle:
            handle.seek(0, os.SEEK_END)
            if handle.tell() == 0:
                return True
            handle.seek(-1, os.SEEK_END)
            return handle.read(1) == b"\n"
    except (OSError, ValueError) as exc:
        raise EmbeddingPersistenceError(
            path,
            f"cannot inspect checkpoint ending ({type(exc).__name__})",
        ) from exc


def _coerce_path(path: str | Path) -> Path:
    try:
        return Path(path)
    except (TypeError, ValueError) as exc:
        raise EmbeddingPersistenceError(
            _INVALID_PATH,
            "path must be a string or Path",
        ) from exc


def _inspect_regular_file(path: str | Path) -> Path:
    file_path = _coerce_path(path)
    try:
        path_stat = file_path.lstat()
    except FileNotFoundError as exc:
        raise EmbeddingPersistenceError(
            file_path,
            "file does not exist",
        ) from exc
    except ValueError as exc:
        raise EmbeddingPersistenceError(
            file_path,
            "path is invalid",
        ) from exc
    except OSError as exc:
        raise EmbeddingPersistenceError(
            file_path,
            f"cannot inspect path ({type(exc).__name__})",
        ) from exc
    if stat.S_ISLNK(path_stat.st_mode):
        raise EmbeddingPersistenceError(
            file_path,
            "path must not be a symbolic link",
        )
    if stat.S_ISDIR(path_stat.st_mode):
        raise EmbeddingPersistenceError(
            file_path,
            "path is a directory, not a file",
        )
    if not stat.S_ISREG(path_stat.st_mode):
        raise EmbeddingPersistenceError(
            file_path,
            "path is not a regular file",
        )
    return file_path


def _write_all(descriptor: int, payload: bytes) -> None:
    view: memoryview = memoryview(payload)
    while view:
        written = os.write(descriptor, view)
        if written <= 0:
            raise OSError("write made no progress")
        view = view[written:]


def _rollback(descriptor: int, original_size: int) -> None:
    with contextlib.suppress(OSError):
        os.ftruncate(descriptor, original_size)
    with contextlib.suppress(OSError):
        os.lseek(descriptor, original_size, os.SEEK_SET)
    with contextlib.suppress(OSError):
        os.fsync(descriptor)


def _fsync_directory(directory: Path) -> None:
    flags = os.O_RDONLY | os.O_DIRECTORY
    try:
        descriptor = os.open(directory, flags)
    except OSError:
        return
    try:
        with contextlib.suppress(OSError):
            os.fsync(descriptor)
    finally:
        with contextlib.suppress(OSError):
            os.close(descriptor)
