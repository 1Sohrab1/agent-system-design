"""Manifest-gated, read-only loading of persisted embedding indexes.

An embedding index is never considered usable on its own: loading requires a
valid sibling manifest and validates every persisted record against that
manifest. Full loading additionally requires the validated chunk JSONL source
and verifies input bytes, counts, identity mapping, and chunk provenance.
No repair, regeneration, or filesystem modification occurs in this module.
"""

from __future__ import annotations

import stat
from dataclasses import dataclass
from pathlib import Path

from study_agent.chunking import Chunk
from study_agent.embeddings.chunk_input import read_embedding_chunk_snapshot
from study_agent.embeddings.errors import (
    EmbeddingIndexError,
    EmbeddingIndexIncompatibleError,
    EmbeddingIndexNotFoundError,
    EmbeddingIndexValidationError,
    EmbeddingInputError,
    EmbeddingManifestError,
    EmbeddingPersistenceError,
)
from study_agent.embeddings.manifest import (
    EmbeddingManifest,
    manifest_path_for,
    read_embedding_manifest,
    record_chunk_provenance_mismatches,
    record_metadata_mismatches,
)
from study_agent.embeddings.models import EmbeddingRecord
from study_agent.embeddings.persistence import read_embedding_records
from study_agent.embeddings.version import EMBEDDING_VERSION

_INVALID_PATH = Path("<embedding-index>")


@dataclass(frozen=True)
class LoadedEmbeddingIndexMetadata:
    """Validated manifest and persisted records without chunk-source content."""

    index_path: Path
    manifest_path: Path
    manifest: EmbeddingManifest
    records: tuple[EmbeddingRecord, ...]

    @property
    def record_count(self) -> int:
        """Return the number of validated embedding records."""

        return len(self.records)


@dataclass(frozen=True)
class LoadedEmbeddingIndex:
    """A manifest-gated embedding index joined to its validated chunk source."""

    index_path: Path
    manifest_path: Path
    chunks_path: Path
    manifest: EmbeddingManifest
    records: tuple[EmbeddingRecord, ...]
    chunks: tuple[Chunk, ...]

    @property
    def record_count(self) -> int:
        """Return the number of validated embedding records."""

        return len(self.records)

    @property
    def chunk_count(self) -> int:
        """Return the number of validated source chunks."""

        return len(self.chunks)


def inspect_embedding_index(index_path: str | Path) -> LoadedEmbeddingIndexMetadata:
    """Load and validate index/manifest metadata without chunk-source access.

    The manifest path is derived deterministically from ``index_path``. Both
    files must be regular files and must not be symbolic links. Records are
    validated against the manifest's identity metadata, counts, and vector
    dimensions. No file is modified or regenerated.
    """

    destination = _coerce_path(index_path, EmbeddingIndexValidationError)
    if not destination.name:
        raise EmbeddingIndexValidationError(
            destination,
            "index path must include a filename",
        )
    _inspect_regular_file(destination, kind="index")
    manifest_path = _manifest_path_for(destination)
    _inspect_regular_file(manifest_path, kind="manifest")

    try:
        manifest = read_embedding_manifest(manifest_path)
    except EmbeddingManifestError as exc:
        raise EmbeddingIndexValidationError(
            manifest_path,
            f"manifest is invalid ({exc.detail})",
        ) from exc

    try:
        records = read_embedding_records(destination)
    except EmbeddingPersistenceError as exc:
        raise EmbeddingIndexValidationError(
            destination,
            f"embedding records are invalid ({exc.detail})",
        ) from exc

    if not records:
        raise EmbeddingIndexValidationError(
            destination,
            "index contains no embedding records",
        )

    seen_chunk_ids: set[str] = set()
    for record in records:
        if record.chunk_id in seen_chunk_ids:
            raise EmbeddingIndexValidationError(
                destination,
                "index contains duplicate chunk_id values",
            )
        seen_chunk_ids.add(record.chunk_id)

    mismatches: list[str] = []

    def add(issue: str) -> None:
        if issue not in mismatches:
            mismatches.append(issue)

    if manifest.embedding_version != EMBEDDING_VERSION:
        add("embedding_version mismatch")
    if manifest.record_count != len(records):
        add("record_count mismatch")
    for issue in record_metadata_mismatches(manifest, records):
        add(issue)
    if mismatches:
        raise EmbeddingIndexIncompatibleError(tuple(mismatches))

    return LoadedEmbeddingIndexMetadata(
        index_path=destination,
        manifest_path=manifest_path,
        manifest=manifest,
        records=records,
    )


def load_embedding_index(
    index_path: str | Path,
    chunks_path: str | Path,
) -> LoadedEmbeddingIndex:
    """Load a manifest-gated index and validate it against its chunk source.

    The index, manifest, and chunk JSONL are all read-only and must be regular,
    non-symlink files. The chunk source is parsed from one byte snapshot whose
    SHA-256 must equal the manifest's ``input_sha256``. Every record must map
    one-to-one to a validated chunk with matching metadata and provenance.
    Any incompatibility raises :class:`EmbeddingIndexIncompatibleError`; no
    repair, regeneration, or overwrite is attempted.
    """

    metadata = inspect_embedding_index(index_path)
    chunk_source = _coerce_path(chunks_path, EmbeddingIndexValidationError)
    if not chunk_source.name:
        raise EmbeddingIndexValidationError(
            chunk_source,
            "chunk source path must include a filename",
        )
    _inspect_regular_file(chunk_source, kind="chunk source")

    try:
        snapshot = read_embedding_chunk_snapshot(chunk_source)
    except EmbeddingInputError as exc:
        raise EmbeddingIndexValidationError(
            chunk_source,
            f"chunk source is invalid ({exc.detail})",
        ) from exc

    chunks = snapshot.chunks
    records = metadata.records
    manifest = metadata.manifest
    mismatches: list[str] = []

    def add(issue: str) -> None:
        if issue not in mismatches:
            mismatches.append(issue)

    if snapshot.input_sha256 != manifest.input_sha256:
        add("input_sha256 mismatch")
    if len(chunks) != manifest.input_chunk_count:
        add("input_chunk_count mismatch")
    if len(records) != len(chunks):
        add("record_count mismatch")

    if any(chunk.chunking_version != manifest.chunking_version for chunk in chunks):
        add("chunking_version mismatch")

    seen_chunk_ids: set[str] = set()
    for chunk in chunks:
        if chunk.chunk_id in seen_chunk_ids:
            raise EmbeddingIndexValidationError(
                chunk_source,
                "chunk source contains duplicate chunk_id values",
            )
        seen_chunk_ids.add(chunk.chunk_id)

    if tuple(record.chunk_id for record in records) != tuple(chunk.chunk_id for chunk in chunks):
        add("record chunk order mismatch")

    chunks_by_id = {chunk.chunk_id: chunk for chunk in chunks}
    for record in records:
        mapped_chunk = chunks_by_id.get(record.chunk_id)
        if mapped_chunk is None:
            add("index record chunk_id mismatch")
            continue
        for field_name in record_chunk_provenance_mismatches(record, mapped_chunk):
            add(f"index record {field_name} mismatch")

    if mismatches:
        raise EmbeddingIndexIncompatibleError(tuple(mismatches))

    return LoadedEmbeddingIndex(
        index_path=metadata.index_path,
        manifest_path=metadata.manifest_path,
        chunks_path=chunk_source,
        manifest=manifest,
        records=records,
        chunks=chunks,
    )


def _manifest_path_for(index_path: Path) -> Path:
    try:
        return manifest_path_for(index_path)
    except ValueError as exc:
        raise EmbeddingIndexValidationError(
            index_path,
            "index path must include a filename for manifest lookup",
        ) from exc


def _coerce_path(
    path: str | Path,
    error_type: type[EmbeddingIndexError],
) -> Path:
    try:
        return Path(path)
    except (TypeError, ValueError) as exc:
        raise error_type(_INVALID_PATH, "path must be a string or Path") from exc


def _inspect_regular_file(path: Path, *, kind: str) -> None:
    try:
        path_stat = path.lstat()
    except FileNotFoundError as exc:
        raise EmbeddingIndexNotFoundError(
            path,
            f"{kind} does not exist",
        ) from exc
    except ValueError as exc:
        raise EmbeddingIndexValidationError(path, "path is invalid") from exc
    except OSError as exc:
        raise EmbeddingIndexValidationError(
            path,
            f"cannot inspect {kind} path ({type(exc).__name__})",
        ) from exc
    if stat.S_ISLNK(path_stat.st_mode):
        raise EmbeddingIndexValidationError(
            path,
            f"{kind} must not be a symbolic link",
        )
    if stat.S_ISDIR(path_stat.st_mode):
        raise EmbeddingIndexValidationError(
            path,
            f"{kind} path is a directory, not a file",
        )
    if not stat.S_ISREG(path_stat.st_mode):
        raise EmbeddingIndexValidationError(
            path,
            f"{kind} path is not a regular file",
        )
