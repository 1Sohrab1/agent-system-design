from __future__ import annotations

import json
from pathlib import Path

import pytest

from study_agent.catalog import ModelSelectionError
from study_agent.config import ModelSelection, ModelSelectionStore


def test_missing_file_returns_empty_default_selection(tmp_path: Path) -> None:
    path = tmp_path / "config" / "model_selection.json"
    store = ModelSelectionStore(path)

    selection = store.load()

    assert selection == ModelSelection()
    assert selection.chat_model_id is None
    assert selection.embedding_model_id is None
    assert not path.exists()


def test_selection_round_trips_with_independent_chat_and_embedding_ids(
    tmp_path: Path,
) -> None:
    store = ModelSelectionStore(tmp_path / "nested" / "model_selection.json")

    chat_update = store.select_chat_model("acme/chat-model")
    embedding_update = store.select_embedding_model("acme/embedding-model")

    assert chat_update.previous.chat_model_id is None
    assert chat_update.current.chat_model_id == "acme/chat-model"
    assert chat_update.embedding_model_changed is False
    assert embedding_update.current.chat_model_id == "acme/chat-model"
    assert embedding_update.current.embedding_model_id == "acme/embedding-model"
    assert embedding_update.embedding_model_changed is True

    loaded = store.load()
    assert loaded.chat_model_id == "acme/chat-model"
    assert loaded.embedding_model_id == "acme/embedding-model"

    raw = json.loads(store.path.read_text(encoding="utf-8"))
    assert raw == {
        "chat_model_id": "acme/chat-model",
        "embedding_model_id": "acme/embedding-model",
        "schema_version": 1,
    }
    assert store.path.stat().st_mode & 0o777 == 0o600


def test_updating_chat_preserves_embedding_and_vice_versa(tmp_path: Path) -> None:
    store = ModelSelectionStore(tmp_path / "model_selection.json")
    store.save(
        ModelSelection(
            chat_model_id="acme/chat-a",
            embedding_model_id="acme/embed-a",
        ),
    )

    store.select_chat_model("acme/chat-b")
    assert store.load() == ModelSelection(
        chat_model_id="acme/chat-b",
        embedding_model_id="acme/embed-a",
    )

    store.select_embedding_model("acme/embed-b")
    assert store.load() == ModelSelection(
        chat_model_id="acme/chat-b",
        embedding_model_id="acme/embed-b",
    )


def test_embedding_model_change_flag_tracks_changes(tmp_path: Path) -> None:
    store = ModelSelectionStore(tmp_path / "model_selection.json")

    first = store.select_embedding_model("acme/embed-a")
    same = store.select_embedding_model("acme/embed-a")
    changed = store.select_embedding_model("acme/embed-b")

    assert first.embedding_model_changed is True
    assert same.embedding_model_changed is False
    assert same.previous.embedding_model_id == "acme/embed-a"
    assert changed.embedding_model_changed is True
    assert changed.previous.embedding_model_id == "acme/embed-a"
    assert changed.current.embedding_model_id == "acme/embed-b"


def test_embedding_index_compatibility_helper(tmp_path: Path) -> None:
    store = ModelSelectionStore(tmp_path / "model_selection.json")

    assert not store.load().is_embedding_index_compatible("acme/embed-a")

    store.select_embedding_model("acme/embed-a")
    selection = store.load()

    assert selection.is_embedding_index_compatible("acme/embed-a")
    assert not selection.is_embedding_index_compatible("acme/embed-b")


def test_atomic_write_replaces_existing_file_without_temp_leftovers(tmp_path: Path) -> None:
    store = ModelSelectionStore(tmp_path / "config" / "model_selection.json")
    store.save(ModelSelection(chat_model_id="acme/chat-a"))
    store.save(ModelSelection(chat_model_id="acme/chat-b"))

    assert store.load().chat_model_id == "acme/chat-b"
    assert sorted(path.name for path in store.path.parent.iterdir()) == [
        "model_selection.json",
    ]


def test_failed_atomic_replace_preserves_previous_file_and_cleans_temp(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store = ModelSelectionStore(tmp_path / "model_selection.json")
    store.save(ModelSelection(chat_model_id="acme/chat-a"))
    original = store.path.read_text(encoding="utf-8")

    def fail_replace(source: object, destination: object) -> None:
        raise OSError("disk full")

    monkeypatch.setattr("study_agent.config.model_selection.os.replace", fail_replace)

    with pytest.raises(ModelSelectionError, match="cannot write selection file"):
        store.save(ModelSelection(chat_model_id="acme/chat-b"))

    assert store.path.read_text(encoding="utf-8") == original
    assert sorted(path.name for path in tmp_path.iterdir()) == ["model_selection.json"]


@pytest.mark.parametrize(
    ("content", "expected"),
    [
        ("not json", "not valid JSON"),
        ("[]", "is invalid"),
        ('{"schema_version": 2}', "is invalid"),
        ('{"schema_version": "1"}', "is invalid"),
        ('{"chat_model_id": 123}', "is invalid"),
        ('{"chat_model_id": ""}', "is invalid"),
        ('{"chat_model_id": " acme/chat"}', "is invalid"),
        ('{"embedding_model_id": "acme/chat\\n"}', "is invalid"),
        ('{"api_key": "file-secret"}', "is invalid"),
    ],
)
def test_malformed_or_invalid_selection_files_raise_safe_errors(
    tmp_path: Path,
    content: str,
    expected: str,
) -> None:
    path = tmp_path / "model_selection.json"
    path.write_text(content, encoding="utf-8")
    store = ModelSelectionStore(path)

    with pytest.raises(ModelSelectionError, match=expected) as error:
        store.load()

    assert "file-secret" not in str(error.value)


def test_invalid_utf8_and_directory_paths_raise_safe_errors(tmp_path: Path) -> None:
    invalid_utf8 = tmp_path / "invalid.json"
    invalid_utf8.write_bytes(b"\xff\xfe")
    with pytest.raises(ModelSelectionError, match="cannot read selection file"):
        ModelSelectionStore(invalid_utf8).load()

    directory = tmp_path / "selection-dir"
    directory.mkdir()
    with pytest.raises(ModelSelectionError, match="is not a file"):
        ModelSelectionStore(directory).load()


@pytest.mark.parametrize("model_id", ["", "  ", " acme/chat", "acme/chat ", "acme/ chat"])
def test_invalid_model_ids_are_rejected_when_selecting(
    tmp_path: Path,
    model_id: str,
) -> None:
    store = ModelSelectionStore(tmp_path / "model_selection.json")

    with pytest.raises(ModelSelectionError):
        store.select_chat_model(model_id)
    with pytest.raises(ModelSelectionError):
        store.select_embedding_model(model_id)

    assert not store.path.exists()


def test_save_rejects_non_selection_values(tmp_path: Path) -> None:
    store = ModelSelectionStore(tmp_path / "model_selection.json")

    with pytest.raises(ModelSelectionError, match="validated ModelSelection"):
        store.save(object())  # type: ignore[arg-type]

    assert not store.path.exists()
