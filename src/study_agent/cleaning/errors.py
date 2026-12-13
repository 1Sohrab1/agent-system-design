"""Public exceptions raised by the text-cleaning API."""

from __future__ import annotations

from pathlib import Path


class CleaningError(Exception):
    """Base class for all text-cleaning failures."""


class CleaningInputError(CleaningError):
    """Raised when raw extraction input cannot be read or is invalid."""

    def __init__(self, path: Path, detail: str) -> None:
        self.path = path
        self.detail = detail
        super().__init__(f"Cannot clean input '{path}': {detail}.")


class CleanedOutputExistsError(CleaningError):
    """Raised when the cleaned output already exists."""

    def __init__(self, path: Path) -> None:
        self.path = path
        super().__init__(f"Cleaned output already exists: {path}. Remove or rename it first.")


class CleanedOutputPathError(CleaningError):
    """Raised when a cleaned output path escapes the allowed directory."""

    def __init__(self, path: Path, output_dir: Path) -> None:
        self.path = path
        self.output_dir = output_dir
        super().__init__(f"Cleaned output path '{path}' must be inside '{output_dir}'.")
