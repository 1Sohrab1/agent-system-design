from __future__ import annotations

import json
from dataclasses import dataclass, field
from io import StringIO
from pathlib import Path

import pytest
from pydantic import SecretStr

from study_agent.catalog import HttpResponse
from study_agent.cli import run_cli
from study_agent.config import ModelSelection, ModelSelectionStore, Settings

_BASE_URL = "https://openrouter.test/api/v1"


@pytest.fixture(autouse=True)
def clear_openrouter_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    monkeypatch.delenv("OPENROUTER_BASE_URL", raising=False)


@dataclass
class FakeTransport:
    catalog_bodies: dict[str, bytes]
    status_code: int = 200
    requests: list[tuple[str, dict[str, str]]] = field(default_factory=list)

    def get(
        self,
        url: str,
        headers: dict[str, str],
        timeout: float,
    ) -> HttpResponse:
        self.requests.append((url, dict(headers)))
        return HttpResponse(
            status_code=self.status_code,
            headers={"content-type": "application/json"},
            body=self.catalog_bodies.get(url, b'{"data": []}'),
        )


def _payload(models: list[dict[str, object]]) -> bytes:
    return json.dumps({"data": models}).encode("utf-8")


def _chat_catalog() -> bytes:
    return _payload(
        [
            {
                "id": "acme/free-chat",
                "name": "Free Chat",
                "description": "A free chat model",
                "context_length": 8192,
                "pricing": {"prompt": "0", "completion": "0", "request": "0"},
            },
            {
                "id": "acme/paid-chat",
                "name": "Paid Chat",
                "context_length": 128000,
                "pricing": {"prompt": "0.000005", "completion": "0.000015"},
            },
            {
                "id": "beta/unknown-chat",
                "name": "Mystery Chat",
            },
        ],
    )


def _embedding_catalog() -> bytes:
    return _payload(
        [
            {
                "id": "acme/free-embed",
                "name": "Free Embed",
                "pricing": {"prompt": "0"},
            },
            {
                "id": "acme/paid-embed",
                "name": "Paid Embed",
                "pricing": {"prompt": "0.00000002"},
                "context_length": 8191,
            },
        ],
    )


def _settings(api_key: SecretStr | None = None) -> Settings:
    return Settings(
        _env_file=None,
        openrouter_base_url=_BASE_URL,
        openrouter_api_key=api_key,
    )


def _transport(
    *,
    chat: bytes | None = None,
    embedding: bytes | None = None,
    status_code: int = 200,
) -> FakeTransport:
    return FakeTransport(
        catalog_bodies={
            f"{_BASE_URL}/models": chat if chat is not None else _chat_catalog(),
            f"{_BASE_URL}/embeddings/models": (
                embedding if embedding is not None else _embedding_catalog()
            ),
        },
        status_code=status_code,
    )


def _run(
    argv: list[str],
    *,
    transport: FakeTransport,
    store: ModelSelectionStore,
    inputs: list[str] | None = None,
    settings: Settings | None = None,
) -> tuple[int, str, str]:
    output = StringIO()
    error_output = StringIO()
    remaining_inputs = list(inputs or [])

    def next_input(prompt: str) -> str:
        if not remaining_inputs:
            raise EOFError(prompt)
        return remaining_inputs.pop(0)

    status = run_cli(
        argv,
        settings=settings if settings is not None else _settings(),
        transport=transport,
        store=store,
        input_fn=next_input,
        output=output,
        error_output=error_output,
    )
    return status, output.getvalue(), error_output.getvalue()


def test_list_chat_models_shows_metadata_and_free_status(tmp_path: Path) -> None:
    transport = _transport()
    store = ModelSelectionStore(tmp_path / "selection.json")

    status, output, errors = _run(["models", "list-chat"], transport=transport, store=store)

    assert status == 0
    assert errors == ""
    assert "acme/free-chat" in output
    assert "Free Chat" in output
    assert "provider: acme" in output
    assert "context length: 8192" in output
    assert "pricing (USD per token): completion=0, prompt=0, request=0" in output
    assert "free: free" in output
    assert "free: paid" in output
    assert "free: unknown (pricing unavailable or incomplete)" in output
    assert len(transport.requests) == 1
    assert transport.requests[0][0] == f"{_BASE_URL}/models"


def test_list_embeddings_uses_embedding_catalog_endpoint(tmp_path: Path) -> None:
    transport = _transport()
    store = ModelSelectionStore(tmp_path / "selection.json")

    status, output, errors = _run(
        ["models", "list-embeddings"],
        transport=transport,
        store=store,
    )

    assert status == 0
    assert errors == ""
    assert "acme/free-embed" in output
    assert "acme/paid-embed" in output
    assert "acme/free-chat" not in output
    assert transport.requests[0][0] == f"{_BASE_URL}/embeddings/models"


@pytest.mark.parametrize(
    ("argv", "expected", "absent"),
    [
        (["models", "list-chat", "--search", "BETA"], "beta/unknown-chat", "acme/free-chat"),
        (["models", "list-chat", "--search", "acme"], "acme/paid-chat", "beta/unknown-chat"),
        (["models", "list-chat", "--free-only"], "acme/free-chat", "acme/paid-chat"),
        (
            ["models", "list-chat", "--search", "chat", "--free-only"],
            "acme/free-chat",
            "beta/unknown-chat",
        ),
        (
            ["models", "list-embeddings", "--free-only"],
            "acme/free-embed",
            "acme/paid-embed",
        ),
    ],
)
def test_search_and_free_only_filters(
    tmp_path: Path,
    argv: list[str],
    expected: str,
    absent: str,
) -> None:
    status, output, errors = _run(
        argv,
        transport=_transport(),
        store=ModelSelectionStore(tmp_path / "selection.json"),
    )

    assert status == 0
    assert errors == ""
    assert expected in output
    assert absent not in output


@pytest.mark.parametrize(
    ("list_command", "select_command", "label"),
    [
        ("list-chat", "select-chat", "chat"),
        ("list-embeddings", "select-embedding", "embedding"),
    ],
)
def test_free_only_clearly_reports_when_no_free_model_exists(
    tmp_path: Path,
    list_command: str,
    select_command: str,
    label: str,
) -> None:
    paid_only = _payload(
        [
            {
                "id": "acme/paid",
                "name": "Paid",
                "pricing": {"prompt": "0.01", "completion": "0.02"},
            },
            {"id": "acme/unknown", "name": "Unknown"},
        ],
    )
    transport = _transport(chat=paid_only, embedding=paid_only)
    store = ModelSelectionStore(tmp_path / "selection.json")

    list_status, list_output, _ = _run(
        ["models", list_command, "--free-only"],
        transport=transport,
        store=store,
    )

    assert list_status == 0
    assert f"No free {label} models available." in list_output

    select_status, select_output, _ = _run(
        ["models", select_command, "--free-only"],
        transport=transport,
        store=store,
    )

    assert select_status == 1
    assert f"No free {label} models available." in select_output
    assert store.load() == ModelSelection()


def test_select_chat_model_persists_without_product_secrets(tmp_path: Path) -> None:
    transport = _transport()
    store = ModelSelectionStore(tmp_path / "selection.json")
    settings = _settings(api_key=SecretStr("cli-secret-key"))

    status, output, errors = _run(
        ["models", "select-chat"],
        transport=transport,
        store=store,
        inputs=["1"],
        settings=settings,
    )

    assert status == 0
    assert errors == ""
    assert "Selected chat model: acme/free-chat" in output
    assert store.load().chat_model_id == "acme/free-chat"
    assert store.load().embedding_model_id is None
    content = store.path.read_text(encoding="utf-8")
    assert "cli-secret-key" not in content
    assert transport.requests[0][1]["Authorization"] == "Bearer cli-secret-key"


def test_select_embedding_persists_independently_and_warns_on_change(
    tmp_path: Path,
) -> None:
    transport = _transport()
    store = ModelSelectionStore(tmp_path / "selection.json")
    _run(
        ["models", "select-chat"],
        transport=transport,
        store=store,
        inputs=["1"],
    )

    first_status, first_output, _ = _run(
        ["models", "select-embedding"],
        transport=transport,
        store=store,
        inputs=["1"],
    )
    assert first_status == 0
    assert "Selected embedding model: acme/free-embed" in first_output
    assert "must be rebuilt" not in first_output
    assert store.load() == ModelSelection(
        chat_model_id="acme/free-chat",
        embedding_model_id="acme/free-embed",
    )

    second_status, second_output, _ = _run(
        ["models", "select-embedding"],
        transport=transport,
        store=store,
        inputs=["2"],
    )
    assert second_status == 0
    assert "Selected embedding model: acme/paid-embed" in second_output
    assert "existing embedding index must be rebuilt" in second_output
    assert store.load() == ModelSelection(
        chat_model_id="acme/free-chat",
        embedding_model_id="acme/paid-embed",
    )


def test_select_reprompts_on_invalid_input_and_can_cancel(tmp_path: Path) -> None:
    transport = _transport()
    store = ModelSelectionStore(tmp_path / "selection.json")

    status, output, _ = _run(
        ["models", "select-chat"],
        transport=transport,
        store=store,
        inputs=["nope", "99", "1"],
    )
    assert status == 0
    assert "Enter a valid model number" in output
    assert "Model number is out of range." in output
    assert store.load().chat_model_id == "acme/free-chat"

    cancel_status, cancel_output, _ = _run(
        ["models", "select-chat"],
        transport=transport,
        store=store,
        inputs=["q"],
    )
    assert cancel_status == 0
    assert "Selection cancelled." in cancel_output
    assert store.load().chat_model_id == "acme/free-chat"


def test_current_selection_does_not_call_catalog(tmp_path: Path) -> None:
    transport = _transport()
    store = ModelSelectionStore(tmp_path / "selection.json")

    status, output, errors = _run(
        ["models", "current"],
        transport=transport,
        store=store,
    )

    assert status == 0
    assert errors == ""
    assert "Chat model: not selected" in output
    assert "Embedding model: not selected" in output
    assert transport.requests == []

    store.save(
        ModelSelection(
            chat_model_id="acme/chat",
            embedding_model_id="acme/embed",
        ),
    )
    status, output, _ = _run(["models", "current"], transport=transport, store=store)
    assert status == 0
    assert "Chat model: acme/chat" in output
    assert "Embedding model: acme/embed" in output
    assert transport.requests == []


def test_selection_file_option_is_used_when_store_not_injected(tmp_path: Path) -> None:
    path = tmp_path / "custom-selection.json"
    path.write_text(
        json.dumps({"schema_version": 1, "chat_model_id": "acme/chat"}),
        encoding="utf-8",
    )
    output = StringIO()
    error_output = StringIO()

    status = run_cli(
        ["--selection-file", str(path), "models", "current"],
        settings=_settings(),
        transport=_transport(),
        output=output,
        error_output=error_output,
    )

    assert status == 0
    assert "Chat model: acme/chat" in output.getvalue()
    assert error_output.getvalue() == ""


def test_malformed_selection_file_is_reported_safely(tmp_path: Path) -> None:
    store = ModelSelectionStore(tmp_path / "selection.json")
    store.path.write_text('{"chat_model_id": "acme/chat", "api_key": "file-secret"}')

    status, output, errors = _run(
        ["models", "current"],
        transport=_transport(),
        store=store,
    )

    assert status == 1
    assert output == ""
    assert "Invalid model selection configuration" in errors
    assert "file-secret" not in errors
    assert store.path.read_text(encoding="utf-8") == (
        '{"chat_model_id": "acme/chat", "api_key": "file-secret"}'
    )


def test_catalog_http_error_is_reported_without_api_key(tmp_path: Path) -> None:
    transport = _transport(status_code=500)
    store = ModelSelectionStore(tmp_path / "selection.json")
    settings = _settings(api_key=SecretStr("must-not-leak-key"))

    status, output, errors = _run(
        ["models", "list-chat"],
        transport=transport,
        store=store,
        settings=settings,
    )

    assert status == 1
    assert output == ""
    assert "Model catalog request failed" in errors
    assert "HTTP 500" in errors
    assert "must-not-leak-key" not in errors
    assert transport.requests[0][1]["Authorization"] == "Bearer must-not-leak-key"


def test_invalid_https_base_url_is_reported_before_network(tmp_path: Path) -> None:
    transport = _transport()
    settings = Settings(
        _env_file=None,
        openrouter_base_url="http://insecure.test/api/v1",
        openrouter_api_key=None,
    )

    status, output, errors = _run(
        ["models", "list-chat"],
        transport=transport,
        store=ModelSelectionStore(tmp_path / "selection.json"),
        settings=settings,
    )

    assert status == 1
    assert output == ""
    assert "must use HTTPS" in errors
    assert transport.requests == []


def test_interactive_menu_can_show_current_and_quit(tmp_path: Path) -> None:
    transport = _transport()
    store = ModelSelectionStore(tmp_path / "selection.json")
    store.save(ModelSelection(chat_model_id="acme/chat"))

    status, output, errors = _run(
        ["models"],
        transport=transport,
        store=store,
        inputs=["5", "6"],
    )

    assert status == 0
    assert errors == ""
    assert "Model management" in output
    assert "Chat model: acme/chat" in output
    assert "Embedding model: not selected" in output
    assert transport.requests == []


def test_interactive_menu_recovers_from_catalog_error(tmp_path: Path) -> None:
    transport = _transport(status_code=503)
    store = ModelSelectionStore(tmp_path / "selection.json")

    status, output, errors = _run(
        ["models"],
        transport=transport,
        store=store,
        inputs=["1", "6"],
    )

    assert status == 0
    assert errors == ""
    assert "Error: Model catalog request failed" in output


def test_no_command_prints_help(tmp_path: Path) -> None:
    status, output, errors = _run(
        [],
        transport=_transport(),
        store=ModelSelectionStore(tmp_path / "selection.json"),
    )

    assert status == 0
    assert "usage: study-agent" in output
    assert errors == ""


def test_eof_during_selection_is_cancelled(tmp_path: Path) -> None:
    transport = _transport()
    store = ModelSelectionStore(tmp_path / "selection.json")

    def raise_eof(prompt: str) -> str:
        raise EOFError(prompt)

    output = StringIO()
    error_output = StringIO()
    status = run_cli(
        ["models", "select-chat"],
        settings=_settings(),
        transport=transport,
        store=store,
        input_fn=raise_eof,
        output=output,
        error_output=error_output,
    )

    assert status == 1
    assert "Cancelled." in error_output.getvalue()
    assert store.load() == ModelSelection()


def test_cli_supports_injected_input_function_without_prompts_printed(
    tmp_path: Path,
) -> None:
    transport = _transport()
    store = ModelSelectionStore(tmp_path / "selection.json")
    prompts: list[str] = []

    def choose_first(prompt: str) -> str:
        prompts.append(prompt)
        return "1"

    output = StringIO()
    status = run_cli(
        ["models", "select-embedding"],
        settings=_settings(),
        transport=transport,
        store=store,
        input_fn=choose_first,
        output=output,
    )

    assert status == 0
    assert prompts == ["Select embedding model number (or 'q' to cancel): "]
    assert store.load().embedding_model_id == "acme/free-embed"


def test_cli_parses_overrides_and_displays_free_variant_and_conditional_status(
    tmp_path: Path,
) -> None:
    chat = _payload(
        [
            {
                "id": "acme/override-chat",
                "name": "Override Chat",
                "pricing": {
                    "prompt": "0",
                    "completion": "0",
                    "request": "0",
                    "image": "0",
                    "web_search": "0",
                    "internal_reasoning": "0",
                    "input_cache_read": "0",
                    "input_cache_write": "0",
                    "overrides": [
                        {
                            "min_prompt_tokens": 200000,
                            "prompt": "0.00001",
                            "completion": "0.00002",
                        },
                    ],
                },
            },
            {
                "id": "acme/free-chat:free",
                "name": "Free Variant",
                "pricing": {
                    "prompt": "0",
                    "completion": "0",
                    "request": "0",
                    "internal_reasoning": "0",
                },
            },
        ],
    )
    transport = _transport(chat=chat)
    store = ModelSelectionStore(tmp_path / "selection.json")

    status, output, errors = _run(
        ["models", "list-chat"],
        transport=transport,
        store=store,
    )
    assert status == 0
    assert errors == ""
    assert "acme/override-chat" in output
    assert "conditional overrides: 1" in output
    assert "free: conditional (not universally free)" in output
    assert "acme/free-chat:free" in output
    assert "free variant: yes (:free)" in output
    assert "free: free" in output

    free_status, free_output, free_errors = _run(
        ["models", "list-chat", "--free-only"],
        transport=transport,
        store=store,
    )
    assert free_status == 0
    assert free_errors == ""
    assert "acme/free-chat:free" in free_output
    assert "acme/override-chat" not in free_output


def test_cli_reports_skipped_invalid_entries_on_stderr(tmp_path: Path) -> None:
    chat = _payload(
        [
            {
                "id": "acme/valid-chat",
                "name": "Valid Chat",
                "pricing": {"prompt": "0", "completion": "0"},
            },
            {
                "id": "acme/broken-chat",
                "name": "Broken Chat",
                "pricing": {
                    "prompt": "0",
                    "completion": "0",
                    "overrides": [{"prompt": True}],
                },
            },
        ],
    )
    transport = _transport(chat=chat)
    store = ModelSelectionStore(tmp_path / "selection.json")

    status, output, errors = _run(
        ["models", "list-chat"],
        transport=transport,
        store=store,
    )

    assert status == 0
    assert "acme/valid-chat" in output
    assert "acme/broken-chat" not in output
    assert "Warning: skipped invalid chat model entry at index 1" in errors
    assert "acme/broken-chat" in errors
    assert "pricing" in errors
    assert "override" in errors
    assert "True" not in errors
    assert store.load() == ModelSelection()

    select_status, select_output, select_errors = _run(
        ["models", "select-chat"],
        transport=transport,
        store=store,
        inputs=["1"],
    )
    assert select_status == 0
    assert "Selected chat model: acme/valid-chat" in select_output
    assert "Warning: skipped invalid chat model entry at index 1" in select_errors
    assert store.load().chat_model_id == "acme/valid-chat"


def test_cli_403_reports_access_denied_once_without_leaking_secrets(
    tmp_path: Path,
) -> None:
    secret_body = json.dumps(
        {"error": "forbidden-body-secret"},
    ).encode("utf-8")
    transport = FakeTransport(
        catalog_bodies={f"{_BASE_URL}/models": secret_body},
        status_code=403,
    )
    store = ModelSelectionStore(tmp_path / "selection.json")
    settings = _settings(api_key=SecretStr("cli-403-secret"))

    status, output, errors = _run(
        ["models", "list-chat"],
        transport=transport,
        store=store,
        settings=settings,
    )

    assert status == 1
    assert output == ""
    assert "HTTP 403" in errors
    assert "denied" in errors.lower()
    assert "cli-403-secret" not in errors
    assert "forbidden-body-secret" not in errors
    assert len(transport.requests) == 1
    assert transport.requests[0][1]["Authorization"] == "Bearer cli-403-secret"
