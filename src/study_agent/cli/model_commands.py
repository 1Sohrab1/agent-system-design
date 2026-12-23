"""CLI operations for discovering and selecting OpenRouter models."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import TextIO

from study_agent.catalog import (
    ModelCatalogError,
    ModelSelectionError,
    OpenRouterModel,
    OpenRouterModelCatalogClient,
    SkippedModelEntry,
    filter_models,
)
from study_agent.config.model_selection import ModelSelectionStore

KIND_CHAT = "chat"
KIND_EMBEDDING = "embedding"


@dataclass(frozen=True)
class ModelCommands:
    """Stateful command handlers with injectable I/O for tests."""

    client: OpenRouterModelCatalogClient
    store: ModelSelectionStore
    input_fn: Callable[[str], str]
    output: TextIO
    warning_output: TextIO

    def _write(self, message: str) -> None:
        print(message, file=self.output)

    def _write_warning(self, message: str) -> None:
        print(message, file=self.warning_output)

    def _fetch_models(
        self,
        kind: str,
    ) -> tuple[tuple[OpenRouterModel, ...], tuple[SkippedModelEntry, ...]]:
        if kind == KIND_CHAT:
            chat_result = self.client.fetch_chat_catalog()
            return chat_result.models, chat_result.skipped
        if kind == KIND_EMBEDDING:
            embedding_result = self.client.fetch_embedding_catalog()
            return embedding_result.models, embedding_result.skipped
        raise ValueError(f"unknown model kind: {kind}")

    def _report_skipped(
        self,
        kind: str,
        skipped: Sequence[SkippedModelEntry],
    ) -> None:
        for entry in skipped:
            model_label = f" (id: {entry.model_id})" if entry.model_id is not None else ""
            self._write_warning(
                f"Warning: skipped invalid {kind} model entry at index "
                f"{entry.index}{model_label}: {entry.detail}",
            )

    def _print_models(
        self,
        models: Sequence[OpenRouterModel],
        kind: str,
    ) -> None:
        for index, model in enumerate(models, start=1):
            self._write(f"{index}. {model.id}")
            self._write(f"   name: {model.display_name}")
            self._write(f"   provider: {model.provider}")
            if model.context_length is not None:
                self._write(f"   context length: {model.context_length}")
            if model.description:
                self._write(f"   description: {model.description}")
            if model.is_free_variant:
                self._write("   free variant: yes (:free)")
            self._write(f"   pricing (USD per token): {model.pricing_summary}")
            if model.free_status == "unknown":
                self._write("   free: unknown (pricing unavailable or incomplete)")
            elif model.free_status == "conditional":
                self._write("   free: conditional (not universally free)")
            else:
                self._write(f"   free: {model.free_status}")
            self._write("")

    def _print_no_models(
        self,
        kind: str,
        *,
        query: str | None,
        free_only: bool,
    ) -> None:
        if free_only:
            self._write(f"No free {kind} models available.")
        elif query:
            self._write(f"No {kind} models match '{query}'.")
        else:
            self._write(f"No {kind} models available.")

    def list_models(
        self,
        kind: str,
        *,
        query: str | None = None,
        free_only: bool = False,
    ) -> int:
        models, skipped = self._fetch_models(kind)
        self._report_skipped(kind, skipped)
        filtered = filter_models(models, query=query, free_only=free_only)
        if not filtered:
            self._print_no_models(kind, query=query, free_only=free_only)
            return 0
        self._print_models(filtered, kind)
        return 0

    def select_model(
        self,
        kind: str,
        *,
        query: str | None = None,
        free_only: bool = False,
    ) -> int:
        models, skipped = self._fetch_models(kind)
        self._report_skipped(kind, skipped)
        filtered = filter_models(models, query=query, free_only=free_only)
        if not filtered:
            self._print_no_models(kind, query=query, free_only=free_only)
            return 1

        self._print_models(filtered, kind)
        selected: OpenRouterModel | None = None
        while selected is None:
            raw_choice = self.input_fn(
                f"Select {kind} model number (or 'q' to cancel): ",
            ).strip()
            if raw_choice.lower() in {"q", "quit", "cancel"}:
                self._write("Selection cancelled.")
                return 0
            try:
                choice = int(raw_choice)
            except ValueError:
                self._write("Enter a valid model number, or 'q' to cancel.")
                continue
            if 1 <= choice <= len(filtered):
                selected = filtered[choice - 1]
            else:
                self._write("Model number is out of range.")

        if kind == KIND_CHAT:
            self.store.select_chat_model(selected.id)
            self._write(f"Selected chat model: {selected.id}")
        else:
            update = self.store.select_embedding_model(selected.id)
            self._write(f"Selected embedding model: {selected.id}")
            if update.embedding_model_changed and update.previous.embedding_model_id is not None:
                self._write(
                    "Embedding model changed; the existing embedding index must be "
                    "rebuilt before reuse.",
                )
        return 0

    def show_current(self) -> int:
        selection = self.store.load()
        self._write(f"Chat model: {selection.chat_model_id or 'not selected'}")
        self._write(
            f"Embedding model: {selection.embedding_model_id or 'not selected'}",
        )
        return 0

    def menu(self) -> int:
        while True:
            self._write("Model management")
            self._write("1. List chat models")
            self._write("2. List embedding models")
            self._write("3. Select chat model")
            self._write("4. Select embedding model")
            self._write("5. Show current selections")
            self._write("6. Quit")
            choice = self.input_fn("Choose an option: ").strip().lower()
            if choice in {"6", "q", "quit"}:
                return 0
            try:
                if choice == "1":
                    self.list_models(KIND_CHAT)
                elif choice == "2":
                    self.list_models(KIND_EMBEDDING)
                elif choice == "3":
                    self.select_model(KIND_CHAT)
                elif choice == "4":
                    self.select_model(KIND_EMBEDDING)
                elif choice == "5":
                    self.show_current()
                else:
                    self._write("Choose an option from 1 to 6.")
            except (ModelCatalogError, ModelSelectionError) as exc:
                self._write(f"Error: {exc}")
