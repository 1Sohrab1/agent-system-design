"""Persistent local model-selection configuration.

Model identifiers are application state, not environment configuration. They
are stored independently of API credentials in a local JSON file that is
ignored by Git. Writes are atomic and loaded data is strictly validated.
"""

from __future__ import annotations

import json
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    StrictStr,
    ValidationError,
    field_validator,
)

from study_agent.catalog.errors import ModelSelectionError

DEFAULT_MODEL_SELECTION_PATH = Path(".study-agent/model_selection.json")


def _validate_model_id(value: str) -> str:
    if not value or value != value.strip():
        raise ValueError("model id must be a non-empty value without surrounding whitespace")
    if any(character.isspace() or ord(character) < 32 for character in value):
        raise ValueError("model id must not contain whitespace or control characters")
    return value


def _validation_detail(exc: ValidationError) -> str:
    errors = exc.errors()
    if not errors:
        return "validation failed"
    first = errors[0]
    location = ".".join(str(part) for part in first.get("loc", ()))
    message = str(first.get("msg", "validation failed"))
    return f"{location}: {message}" if location else message


class ModelSelection(BaseModel):
    """Independently persisted chat and embedding model choices."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    schema_version: Literal[1] = 1
    chat_model_id: StrictStr | None = None
    embedding_model_id: StrictStr | None = None

    @field_validator("chat_model_id", "embedding_model_id")
    @classmethod
    def _validate_optional_model_id(cls, value: str | None) -> str | None:
        if value is None:
            return None
        return _validate_model_id(value)

    def is_embedding_index_compatible(self, index_embedding_model_id: str) -> bool:
        """Return whether an existing index was built with the selected model.

        A future embedding index manifest should record the model id that
        produced its vectors. When that id does not equal the selected
        embedding model, the index must be considered stale and rebuilt.
        """

        return (
            self.embedding_model_id is not None
            and self.embedding_model_id == index_embedding_model_id
        )


@dataclass(frozen=True)
class SelectionUpdate:
    """Result of changing one persisted model selection."""

    previous: ModelSelection
    current: ModelSelection
    embedding_model_changed: bool


class ModelSelectionStore:
    """Read and atomically write local model selections."""

    def __init__(self, path: Path = DEFAULT_MODEL_SELECTION_PATH) -> None:
        self.path = Path(path)

    def load(self) -> ModelSelection:
        """Load selections, returning empty defaults when the file is absent."""

        if not self.path.exists():
            return ModelSelection()
        if not self.path.is_file():
            raise ModelSelectionError(f"selection path '{self.path}' is not a file")

        try:
            text = self.path.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError) as exc:
            raise ModelSelectionError(
                f"cannot read selection file '{self.path}' ({type(exc).__name__})",
            ) from exc

        try:
            payload = json.loads(text)
        except json.JSONDecodeError as exc:
            raise ModelSelectionError(
                f"selection file '{self.path}' is not valid JSON",
            ) from exc

        try:
            return ModelSelection.model_validate(payload)
        except ValidationError as exc:
            raise ModelSelectionError(
                f"selection file '{self.path}' is invalid: {_validation_detail(exc)}",
            ) from exc

    def save(self, selection: ModelSelection) -> None:
        """Atomically persist a validated selection with owner-only permissions."""

        if not isinstance(selection, ModelSelection):
            raise ModelSelectionError("only a validated ModelSelection can be saved")

        payload = (
            json.dumps(
                selection.model_dump(mode="json"),
                indent=2,
                sort_keys=True,
            )
            + "\n"
        )

        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            descriptor, temporary_name = tempfile.mkstemp(
                prefix=f".{self.path.name}.",
                suffix=".tmp",
                dir=self.path.parent,
            )
        except OSError as exc:
            raise ModelSelectionError(
                f"cannot prepare selection file '{self.path}' ({type(exc).__name__})",
            ) from exc

        temporary_path = Path(temporary_name)
        try:
            with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
                handle.write(payload)
                handle.flush()
                os.fsync(handle.fileno())
            os.chmod(temporary_path, 0o600)
            os.replace(temporary_path, self.path)
        except OSError as exc:
            temporary_path.unlink(missing_ok=True)
            raise ModelSelectionError(
                f"cannot write selection file '{self.path}' ({type(exc).__name__})",
            ) from exc

    def select_chat_model(self, model_id: str) -> SelectionUpdate:
        """Persist a chat model id without changing the embedding selection."""

        try:
            validated_id = _validate_model_id(model_id)
        except ValueError as exc:
            raise ModelSelectionError("chat model id is invalid") from exc

        previous = self.load()
        current = previous.model_copy(update={"chat_model_id": validated_id})
        self.save(current)
        return SelectionUpdate(
            previous=previous,
            current=current,
            embedding_model_changed=False,
        )

    def select_embedding_model(self, model_id: str) -> SelectionUpdate:
        """Persist an embedding model id and report whether it changed.

        Callers must treat ``embedding_model_changed`` as a signal that any
        existing embedding index built with the previous model is stale.
        """

        try:
            validated_id = _validate_model_id(model_id)
        except ValueError as exc:
            raise ModelSelectionError("embedding model id is invalid") from exc

        previous = self.load()
        current = previous.model_copy(update={"embedding_model_id": validated_id})
        self.save(current)
        return SelectionUpdate(
            previous=previous,
            current=current,
            embedding_model_changed=previous.embedding_model_id != validated_id,
        )
