"""Validated metadata manifests for generated embedding indexes.

A manifest records the compatibility-critical identity of an embedding index
and the exact input and embedding configuration used to produce it. It never
contains API credentials, raw chunk text, embedding vectors, or provider
response bodies.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import stat
import tempfile
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StrictInt,
    StrictStr,
    ValidationError,
    field_validator,
    model_validator,
)

from study_agent.chunking.models import Chunk
from study_agent.embeddings.batching import compute_input_sha256
from study_agent.embeddings.config import EmbeddingConfig
from study_agent.embeddings.errors import (
    EmbeddingIndexIncompatibleError,
    EmbeddingManifestError,
    EmbeddingManifestExistsError,
)
from study_agent.embeddings.models import EmbeddingRecord
from study_agent.embeddings.version import EMBEDDING_VERSION

EMBEDDING_MANIFEST_VERSION: Literal[1] = 1
_SHA256_PATTERN = r"^[0-9a-f]{64}$"
_INVALID_PATH = Path("<embedding-manifest>")


class _FrozenModel(BaseModel):
    """Base model whose instances cannot be mutated after construction."""

    model_config = ConfigDict(frozen=True, extra="forbid")


class EmbeddingManifest(_FrozenModel):
    """Immutable, strictly validated metadata for one embedding index.

    ``manifest_version``, ``embedding_version``, ``provider``, model ids,
    vector dimensions, input hash, counts, and chunking version define index
    compatibility. ``input_filename``, ``created_at``, and
    ``embedding_config`` are informational reproducibility metadata.
    """

    manifest_version: Literal[1] = EMBEDDING_MANIFEST_VERSION
    embedding_version: StrictStr = Field(min_length=1)
    provider: StrictStr = Field(min_length=1)
    requested_model: StrictStr = Field(min_length=1)
    returned_model: StrictStr = Field(min_length=1)
    dimensions: StrictInt = Field(gt=0)
    input_filename: StrictStr = Field(min_length=1)
    input_sha256: StrictStr = Field(pattern=_SHA256_PATTERN)
    input_chunk_count: StrictInt = Field(gt=0)
    record_count: StrictInt = Field(gt=0)
    chunking_version: StrictStr = Field(min_length=1)
    created_at: datetime
    embedding_config: EmbeddingConfig

    @field_validator("manifest_version", mode="before")
    @classmethod
    def _validate_manifest_version(cls, value: object) -> object:
        if isinstance(value, bool) or not isinstance(value, int):
            raise ValueError("manifest_version must be the integer 1")
        return value

    @field_validator("input_sha256")
    @classmethod
    def _validate_input_sha256(cls, value: str) -> str:
        if len(value) != 64 or any(character not in "0123456789abcdef" for character in value):
            raise ValueError("input_sha256 must be a lowercase hexadecimal SHA-256 digest")
        return value

    @field_validator("created_at", mode="before")
    @classmethod
    def _validate_created_at_input(cls, value: object) -> object:
        if isinstance(value, bool) or not isinstance(value, (str, datetime)):
            raise ValueError("created_at must be an ISO-8601 string or datetime")
        return value

    @field_validator("created_at")
    @classmethod
    def _validate_created_at(cls, value: datetime) -> datetime:
        if value.tzinfo is None or value.utcoffset() is None:
            raise ValueError("created_at must be timezone-aware")
        return value

    @model_validator(mode="after")
    def _validate_counts(self) -> EmbeddingManifest:
        if self.record_count != self.input_chunk_count:
            raise ValueError("record_count must equal input_chunk_count")
        return self


@dataclass(frozen=True)
class EmbeddingManifestCheck:
    """Deterministic compatibility result for a manifest and current state."""

    mismatches: tuple[str, ...]

    @property
    def compatible(self) -> bool:
        """Return whether no compatibility mismatches were found."""

        return not self.mismatches

    def raise_for_incompatibility(self) -> None:
        """Raise a typed error when the index is incompatible."""

        if self.mismatches:
            raise EmbeddingIndexIncompatibleError(self.mismatches)


def manifest_path_for(output_path: str | Path) -> Path:
    """Return the deterministic sibling manifest path for an embedding output."""

    destination = Path(output_path)
    if not destination.name:
        raise ValueError("embedding output path must include a filename")
    return destination.with_name(f"{destination.name}.manifest.json")


def compute_input_file_sha256(path: str | Path) -> str:
    """Return the SHA-256 hex digest of the exact bytes of a regular input file."""

    file_path = _inspect_regular_file(path)
    digest = hashlib.sha256()
    try:
        with file_path.open("rb") as handle:
            for block in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(block)
    except OSError as exc:
        raise EmbeddingManifestError(
            file_path,
            f"cannot read input file ({type(exc).__name__})",
        ) from exc
    return digest.hexdigest()


def record_chunk_provenance_mismatches(
    record: EmbeddingRecord,
    chunk: Chunk,
) -> tuple[str, ...]:
    """Return the chunk provenance fields where an embedding record disagrees."""

    checks: tuple[tuple[str, object, object], ...] = (
        ("chunk_id", record.chunk_id, chunk.chunk_id),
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
    return tuple(field_name for field_name, actual, expected in checks if actual != expected)


def record_metadata_mismatches(
    manifest: EmbeddingManifest,
    records: Sequence[EmbeddingRecord],
) -> tuple[str, ...]:
    """Return metadata mismatches between manifest and persisted records."""

    mismatches: list[str] = []

    def add(issue: str) -> None:
        if issue not in mismatches:
            mismatches.append(issue)

    ordered_records = tuple(records)
    if any(record.embedding_version != manifest.embedding_version for record in ordered_records):
        add("index record embedding_version mismatch")
    if any(record.provider != manifest.provider for record in ordered_records):
        add("index record provider mismatch")
    if any(record.requested_model != manifest.requested_model for record in ordered_records):
        add("index record requested_model mismatch")
    if any(record.returned_model != manifest.returned_model for record in ordered_records):
        add("index record returned_model mismatch")
    if any(record.dimensions != manifest.dimensions for record in ordered_records):
        add("index record dimensions mismatch")
    if any(record.chunking_version != manifest.chunking_version for record in ordered_records):
        add("index record chunking_version mismatch")
    return tuple(mismatches)


def build_embedding_manifest(
    *,
    input_path: str | Path,
    input_sha256: str,
    chunks: Sequence[Chunk],
    records: Sequence[EmbeddingRecord],
    config: EmbeddingConfig | None = None,
    created_at: datetime | None = None,
) -> EmbeddingManifest:
    """Build a manifest from a completed index and its snapshotted input.

    ``input_sha256`` must be the digest of the exact input bytes from which
    ``chunks`` were parsed. This function never re-reads or re-hashes the input
    file, preventing a time-of-check/time-of-use mismatch.
    """

    source_path = _coerce_path(input_path)
    if config is not None and not isinstance(config, EmbeddingConfig):
        raise EmbeddingManifestError(source_path, "embedding config must be an EmbeddingConfig")

    ordered_chunks = tuple(chunks)
    ordered_records = tuple(records)
    if not ordered_chunks:
        raise EmbeddingManifestError(source_path, "input chunks must contain at least one chunk")
    if not ordered_records:
        raise EmbeddingManifestError(
            source_path,
            "embedding records must contain at least one record",
        )
    if any(not isinstance(chunk, Chunk) for chunk in ordered_chunks):
        raise EmbeddingManifestError(source_path, "input items must be Chunk objects")
    if any(not isinstance(record, EmbeddingRecord) for record in ordered_records):
        raise EmbeddingManifestError(source_path, "index items must be EmbeddingRecord objects")
    if len(ordered_chunks) != len(ordered_records):
        raise EmbeddingManifestError(
            source_path,
            "input chunk count must equal embedding record count",
        )
    if len({chunk.chunk_id for chunk in ordered_chunks}) != len(ordered_chunks):
        raise EmbeddingManifestError(source_path, "input chunks contain duplicate chunk_id values")
    if tuple(record.chunk_id for record in ordered_records) != tuple(
        chunk.chunk_id for chunk in ordered_chunks
    ):
        raise EmbeddingManifestError(
            source_path,
            "embedding records must match input chunks in order",
        )

    chunking_versions = {chunk.chunking_version for chunk in ordered_chunks}
    if len(chunking_versions) != 1:
        raise EmbeddingManifestError(source_path, "input chunks have inconsistent chunking_version")
    chunking_version = next(iter(chunking_versions))

    for record, chunk in zip(ordered_records, ordered_chunks, strict=True):
        provenance_mismatches = record_chunk_provenance_mismatches(record, chunk)
        if provenance_mismatches:
            raise EmbeddingManifestError(
                source_path,
                "embedding record for chunk "
                f"{chunk.chunk_index} has a mismatched {provenance_mismatches[0]}",
            )

    embedding_versions = {record.embedding_version for record in ordered_records}
    if len(embedding_versions) != 1:
        raise EmbeddingManifestError(
            source_path,
            "embedding records have inconsistent embedding_version",
        )
    providers = {record.provider for record in ordered_records}
    if len(providers) != 1:
        raise EmbeddingManifestError(
            source_path,
            "embedding records have inconsistent provider",
        )
    requested_models = {record.requested_model for record in ordered_records}
    if len(requested_models) != 1:
        raise EmbeddingManifestError(
            source_path,
            "embedding records have inconsistent requested_model",
        )
    returned_models = {record.returned_model for record in ordered_records}
    if len(returned_models) != 1:
        raise EmbeddingManifestError(
            source_path,
            "embedding records have inconsistent returned_model",
        )
    dimensions = {record.dimensions for record in ordered_records}
    if len(dimensions) != 1:
        raise EmbeddingManifestError(
            source_path,
            "embedding records have inconsistent dimensions",
        )
    record_chunking_versions = {record.chunking_version for record in ordered_records}
    if len(record_chunking_versions) != 1:
        raise EmbeddingManifestError(
            source_path,
            "embedding records have inconsistent chunking_version",
        )
    if next(iter(record_chunking_versions)) != chunking_version:
        raise EmbeddingManifestError(
            source_path,
            "embedding record chunking_version does not match input chunks",
        )

    filename = source_path.name
    if not filename:
        raise EmbeddingManifestError(source_path, "input path must include a filename")
    resolved_created_at = created_at if created_at is not None else datetime.now(UTC)
    resolved_config = config if config is not None else EmbeddingConfig()
    try:
        return EmbeddingManifest(
            embedding_version=next(iter(embedding_versions)),
            provider=next(iter(providers)),
            requested_model=next(iter(requested_models)),
            returned_model=next(iter(returned_models)),
            dimensions=next(iter(dimensions)),
            input_filename=filename,
            input_sha256=input_sha256,
            input_chunk_count=len(ordered_chunks),
            record_count=len(ordered_records),
            chunking_version=chunking_version,
            created_at=resolved_created_at,
            embedding_config=resolved_config,
        )
    except ValidationError as exc:
        raise EmbeddingManifestError(
            source_path,
            f"manifest metadata is invalid: {_validation_detail(exc)}",
        ) from exc


def read_embedding_manifest(path: str | Path) -> EmbeddingManifest:
    """Read and strictly validate an existing manifest without modifying it."""

    manifest_path = _inspect_regular_file(path)
    try:
        payload = manifest_path.read_text(encoding="utf-8")
    except UnicodeDecodeError as exc:
        raise EmbeddingManifestError(
            manifest_path,
            "manifest is not valid UTF-8",
        ) from exc
    except OSError as exc:
        raise EmbeddingManifestError(
            manifest_path,
            f"cannot read manifest ({type(exc).__name__})",
        ) from exc

    try:
        decoded: object = json.loads(payload)
    except json.JSONDecodeError as exc:
        raise EmbeddingManifestError(
            manifest_path,
            "manifest is not valid JSON",
        ) from exc

    if not isinstance(decoded, dict) or "manifest_version" not in decoded:
        raise EmbeddingManifestError(
            manifest_path,
            "manifest is not a valid embedding manifest",
        )

    try:
        return EmbeddingManifest.model_validate(decoded)
    except ValidationError as exc:
        raise EmbeddingManifestError(
            manifest_path,
            "manifest is not a valid embedding manifest",
        ) from exc


def write_embedding_manifest(
    manifest: EmbeddingManifest,
    path: str | Path,
) -> Path:
    """Atomically write a complete manifest without overwriting an existing one.

    The manifest is serialized to a temporary file in the destination
    directory, flushed and fsynced, then hard-linked into place so a partial
    write cannot be mistaken for a valid manifest.
    """

    destination = _coerce_path(path)
    if not destination.name:
        raise EmbeddingManifestError(
            destination,
            "manifest path must include a filename",
        )
    if not isinstance(manifest, EmbeddingManifest):
        raise EmbeddingManifestError(
            destination,
            "only a validated EmbeddingManifest can be written",
        )

    try:
        payload = (
            json.dumps(
                manifest.model_dump(mode="json"),
                indent=2,
                sort_keys=True,
                ensure_ascii=False,
            )
            + "\n"
        ).encode("utf-8")
    except (TypeError, ValueError, UnicodeEncodeError) as exc:
        raise EmbeddingManifestError(
            destination,
            "manifest could not be serialized",
        ) from exc

    if destination.exists() or destination.is_symlink():
        raise EmbeddingManifestExistsError(destination)
    try:
        destination.parent.mkdir(parents=True, exist_ok=True)
    except (OSError, ValueError) as exc:
        raise EmbeddingManifestError(
            destination,
            f"cannot create manifest directory ({type(exc).__name__})",
        ) from exc

    descriptor: int | None = None
    temporary_path: Path | None = None
    try:
        descriptor, temporary_name = tempfile.mkstemp(
            prefix=f".{destination.name}.",
            suffix=".tmp",
            dir=destination.parent,
        )
        temporary_path = Path(temporary_name)
        with os.fdopen(descriptor, "wb") as handle:
            descriptor = None
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        try:
            os.link(temporary_path, destination)
        except FileExistsError as exc:
            raise EmbeddingManifestExistsError(destination) from exc
        except OSError as exc:
            raise EmbeddingManifestError(
                destination,
                f"cannot publish manifest ({type(exc).__name__})",
            ) from exc
        _fsync_directory(destination.parent)
    except EmbeddingManifestError:
        raise
    except OSError as exc:
        raise EmbeddingManifestError(
            destination,
            f"cannot write manifest ({type(exc).__name__})",
        ) from exc
    finally:
        if descriptor is not None:
            with contextlib.suppress(OSError):
                os.close(descriptor)
        if temporary_path is not None:
            with contextlib.suppress(OSError):
                temporary_path.unlink()
    return destination


def check_embedding_manifest_compatibility(
    manifest: EmbeddingManifest,
    *,
    input_path: str | Path,
    chunks: Sequence[Chunk],
    records: Sequence[EmbeddingRecord],
    provider: str,
    requested_model: str,
    returned_model: str | None = None,
    dimensions: int | None = None,
) -> EmbeddingManifestCheck:
    """Return deterministic compatibility mismatches for a current index state."""

    mismatches: list[str] = []

    def add(issue: str) -> None:
        if issue not in mismatches:
            mismatches.append(issue)

    if manifest.embedding_version != EMBEDDING_VERSION:
        add("embedding_version mismatch")
    if manifest.provider != provider:
        add("provider mismatch")
    if manifest.requested_model != requested_model:
        add("requested_model mismatch")
    if returned_model is not None and manifest.returned_model != returned_model:
        add("returned_model mismatch")
    if manifest.input_sha256 != compute_input_file_sha256(input_path):
        add("input_sha256 mismatch")

    ordered_chunks = tuple(chunks)
    ordered_records = tuple(records)
    if manifest.input_chunk_count != len(ordered_chunks):
        add("input_chunk_count mismatch")
    if manifest.record_count != len(ordered_records):
        add("record_count mismatch")

    chunking_versions = {chunk.chunking_version for chunk in ordered_chunks}
    if chunking_versions != {manifest.chunking_version}:
        add("chunking_version mismatch")
    if dimensions is not None and manifest.dimensions != dimensions:
        add("dimensions mismatch")

    for issue in record_metadata_mismatches(manifest, ordered_records):
        add(issue)
    if tuple(record.chunk_id for record in ordered_records) != tuple(
        chunk.chunk_id for chunk in ordered_chunks
    ):
        add("record chunk order mismatch")

    chunks_by_id = {chunk.chunk_id: chunk for chunk in ordered_chunks}
    for record in ordered_records:
        chunk = chunks_by_id.get(record.chunk_id)
        if chunk is None:
            add("index record chunk_id mismatch")
            continue
        for field_name in record_chunk_provenance_mismatches(record, chunk):
            add(f"index record {field_name} mismatch")

    return EmbeddingManifestCheck(mismatches=tuple(mismatches))


def validate_embedding_manifest_compatibility(
    manifest: EmbeddingManifest,
    *,
    input_path: str | Path,
    chunks: Sequence[Chunk],
    records: Sequence[EmbeddingRecord],
    provider: str,
    requested_model: str,
    returned_model: str | None = None,
    dimensions: int | None = None,
) -> None:
    """Raise :class:`EmbeddingIndexIncompatibleError` for any mismatch."""

    check_embedding_manifest_compatibility(
        manifest,
        input_path=input_path,
        chunks=chunks,
        records=records,
        provider=provider,
        requested_model=requested_model,
        returned_model=returned_model,
        dimensions=dimensions,
    ).raise_for_incompatibility()


def _validation_detail(exc: ValidationError) -> str:
    errors = exc.errors()
    if not errors:
        return "validation failed"
    first = errors[0]
    location = ".".join(str(part) for part in first.get("loc", ()))
    message = str(first.get("msg", "validation failed"))
    return f"{location}: {message}" if location else message


def _coerce_path(path: str | Path) -> Path:
    try:
        return Path(path)
    except (TypeError, ValueError) as exc:
        raise EmbeddingManifestError(
            _INVALID_PATH,
            "path must be a string or Path",
        ) from exc


def _inspect_regular_file(path: str | Path) -> Path:
    file_path = _coerce_path(path)
    try:
        path_stat = file_path.lstat()
    except FileNotFoundError as exc:
        raise EmbeddingManifestError(
            file_path,
            "file does not exist",
        ) from exc
    except ValueError as exc:
        raise EmbeddingManifestError(
            file_path,
            "path is invalid",
        ) from exc
    except OSError as exc:
        raise EmbeddingManifestError(
            file_path,
            f"cannot inspect path ({type(exc).__name__})",
        ) from exc
    if stat.S_ISLNK(path_stat.st_mode):
        raise EmbeddingManifestError(
            file_path,
            "path must not be a symbolic link",
        )
    if stat.S_ISDIR(path_stat.st_mode):
        raise EmbeddingManifestError(
            file_path,
            "path is a directory, not a file",
        )
    if not stat.S_ISREG(path_stat.st_mode):
        raise EmbeddingManifestError(
            file_path,
            "path is not a regular file",
        )
    return file_path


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
