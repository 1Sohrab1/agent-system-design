from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

import pytest
from pydantic import SecretStr, ValidationError

from study_agent.chat import (
    ChatConfig,
    ChatConfigurationError,
    ChatHttpResponse,
    ChatInputError,
    ChatMessage,
    ChatProviderError,
    ChatResponse,
    ChatResponseError,
    ChatRole,
    ChatTimeoutError,
    ChatUsage,
    OpenRouterChatProvider,
)
from study_agent.config import ModelSelection, ModelSelectionStore, Settings

_BASE_URL = "https://openrouter.test/api/v1"
_MODEL = "acme/test-chat:free"
_API_KEY = "super-secret-chat-key"


@dataclass
class FakeTransport:
    outcomes: list[ChatHttpResponse | Exception] = field(default_factory=list)
    requests: list[tuple[str, dict[str, str], bytes, float]] = field(default_factory=list)

    def post(
        self,
        url: str,
        headers: dict[str, str],
        body: bytes,
        timeout: float,
    ) -> ChatHttpResponse:
        self.requests.append((url, dict(headers), body, timeout))
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


_DEFAULT_API_KEY = SecretStr(_API_KEY)


def _settings(
    *,
    api_key: SecretStr | None = _DEFAULT_API_KEY,
    base_url: str = _BASE_URL,
) -> Settings:
    return Settings(
        _env_file=None,
        openrouter_api_key=api_key,
        openrouter_base_url=base_url,
    )


def _response(
    *,
    status_code: int = 200,
    body: bytes | None = None,
    payload: object | None = None,
) -> ChatHttpResponse:
    if body is None:
        if payload is None:
            payload = {
                "model": _MODEL,
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": "پاسخ معتبر"},
                        "finish_reason": "stop",
                    },
                ],
                "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
            }
        body = json.dumps(payload).encode("utf-8")
    return ChatHttpResponse(
        status_code=status_code,
        headers={"content-type": "application/json"},
        body=body,
    )


def _provider(
    transport: FakeTransport,
    *,
    config: ChatConfig | None = None,
    settings: Settings | None = None,
    model_id: str = _MODEL,
) -> OpenRouterChatProvider:
    return OpenRouterChatProvider(
        settings=settings if settings is not None else _settings(),
        model_id=model_id,
        config=config if config is not None else ChatConfig(),
        transport=transport,
    )


def test_complete_sends_validated_request_and_parses_response() -> None:
    transport = FakeTransport(outcomes=[_response()])
    config = ChatConfig(request_timeout_seconds=12.5, max_tokens=321)
    provider = _provider(transport, config=config)

    response = provider.complete(
        (
            ChatMessage(role=ChatRole.SYSTEM, content="system rules"),
            ChatMessage(role=ChatRole.USER, content="student question"),
        ),
    )

    assert provider.model_id == _MODEL
    assert provider.provider_name == "openrouter"
    assert provider.endpoint == f"{_BASE_URL}/chat/completions"
    assert response == ChatResponse(
        returned_model=_MODEL,
        content="پاسخ معتبر",
        finish_reason="stop",
        usage=ChatUsage(prompt_tokens=10, completion_tokens=5, total_tokens=15),
    )

    assert len(transport.requests) == 1
    url, headers, body, timeout = transport.requests[0]
    assert url == f"{_BASE_URL}/chat/completions"
    assert headers["Authorization"] == f"Bearer {_API_KEY}"
    assert headers["Content-Type"] == "application/json"
    assert headers["Accept"] == "application/json"
    assert timeout == 12.5
    assert json.loads(body) == {
        "model": _MODEL,
        "messages": [
            {"role": "system", "content": "system rules"},
            {"role": "user", "content": "student question"},
        ],
        "max_tokens": 321,
    }


@pytest.mark.parametrize(
    ("body", "expected"),
    [
        (b"not json", "not valid UTF-8 JSON"),
        (b"[]", "must be a JSON object"),
        (b'{"choices": []}', "model"),
        (
            b'{"model": "other/model", "choices": ['
            b'{"index": 0, "message": {"role": "assistant", "content": "x"}}]}',
            "returned model",
        ),
        (b'{"model": "acme/test-chat:free"}', "missing the 'choices' field"),
        (
            b'{"model": "acme/test-chat:free", "choices": {}}',
            "must be a list",
        ),
        (
            b'{"model": "acme/test-chat:free", "choices": []}',
            "must not be empty",
        ),
        (
            b'{"model": "acme/test-chat:free", "choices": ['
            b'{"index": 0, "message": {"role": "assistant", "content": "a"}},'
            b'{"index": 1, "message": {"role": "assistant", "content": "b"}}]}',
            "exactly one choice",
        ),
        (
            b'{"model": "acme/test-chat:free", "choices": ['
            b'{"index": 0, "message": {"role": "assistant", "content": ""}}]}',
            "content",
        ),
        (
            b'{"model": "acme/test-chat:free", "choices": ['
            b'{"index": 0, "message": {"role": "user", "content": "x"}}]}',
            "role",
        ),
        (
            b'{"model": "acme/test-chat:free", "choices": ['
            b'{"index": 0, "message": {"role": "assistant", "content": "   "}}]}',
            "content",
        ),
        (
            b'{"model": "acme/test-chat:free", "choices": ['
            b'{"index": 0, "message": {"role": "assistant", "content": "ok"}, '
            b'"finish_reason": "   "}]}',
            "finish_reason",
        ),
        (
            b'{"model": "acme/test-chat:free", "choices": ['
            b'{"index": 0, "message": {"role": "assistant", "content": "ok"}}], '
            b'"usage": {"prompt_tokens": -1}}',
            "usage",
        ),
    ],
)
def test_malformed_or_invalid_response_shapes_raise_response_error(
    body: bytes,
    expected: str,
) -> None:
    provider = _provider(FakeTransport(outcomes=[_response(body=body)]))

    with pytest.raises(ChatResponseError) as exc_info:
        provider.complete((ChatMessage(role=ChatRole.USER, content="q"),))

    assert expected in str(exc_info.value)
    assert _API_KEY not in str(exc_info.value)


def test_missing_content_and_missing_message_raise_response_error() -> None:
    missing_content = _provider(
        FakeTransport(
            outcomes=[
                _response(
                    payload={
                        "model": _MODEL,
                        "choices": [{"index": 0, "message": {"role": "assistant"}}],
                    },
                ),
            ],
        ),
    )
    with pytest.raises(ChatResponseError, match="missing 'content'"):
        missing_content.complete((ChatMessage(role=ChatRole.USER, content="q"),))

    missing_message = _provider(
        FakeTransport(
            outcomes=[
                _response(
                    payload={"model": _MODEL, "choices": [{"index": 0}]},
                ),
            ],
        ),
    )
    with pytest.raises(ChatResponseError, match="missing 'message'"):
        missing_message.complete((ChatMessage(role=ChatRole.USER, content="q"),))


def test_non_200_status_returns_typed_provider_errors_without_raw_body() -> None:
    secret_body = b'{"error": "raw provider body with super-secret-chat-key"}'
    for status_code, expected, error_type in [
        (400, "bad request", ChatProviderError),
        (401, "authentication failed", ChatProviderError),
        (403, "access denied", ChatProviderError),
        (404, "endpoint not found", ChatProviderError),
        (408, "request timed out", ChatTimeoutError),
        (429, "rate limited", ChatProviderError),
        (500, "provider server error", ChatProviderError),
        (503, "provider server error", ChatProviderError),
        (418, "unexpected HTTP status", ChatProviderError),
    ]:
        transport = FakeTransport(
            outcomes=[_response(status_code=status_code, body=secret_body)],
        )
        provider = _provider(transport)

        with pytest.raises(error_type) as exc_info:
            provider.complete((ChatMessage(role=ChatRole.USER, content="q"),))

        error = exc_info.value
        assert expected in str(error)
        assert f"HTTP {status_code}" in str(error)
        assert error.status_code == status_code
        assert "raw provider body" not in str(error)
        assert _API_KEY not in str(error)
        assert len(transport.requests) == 1


def test_timeout_network_and_unexpected_transport_failures_are_sanitized() -> None:
    timeout_provider = _provider(FakeTransport(outcomes=[TimeoutError("secret timeout")]))
    with pytest.raises(ChatTimeoutError) as timeout_exc:
        timeout_provider.complete((ChatMessage(role=ChatRole.USER, content="q"),))
    assert "timed out" in str(timeout_exc.value)
    assert "secret timeout" not in str(timeout_exc.value)

    network_provider = _provider(
        FakeTransport(outcomes=[ConnectionError(f"failure {_API_KEY}")]),
    )
    with pytest.raises(ChatProviderError) as network_exc:
        network_provider.complete((ChatMessage(role=ChatRole.USER, content="q"),))
    assert "network failure (ConnectionError)" in str(network_exc.value)
    assert _API_KEY not in str(network_exc.value)

    unexpected_provider = _provider(
        FakeTransport(outcomes=[RuntimeError(f"boom {_API_KEY}")]),
    )
    with pytest.raises(ChatProviderError) as unexpected_exc:
        unexpected_provider.complete((ChatMessage(role=ChatRole.USER, content="q"),))
    assert "transport failure (RuntimeError)" in str(unexpected_exc.value)
    assert _API_KEY not in str(unexpected_exc.value)


def test_provider_does_not_retry_or_switch_models() -> None:
    transport = FakeTransport(
        outcomes=[
            ChatProviderError("synthetic failure", status_code=503),
            _response(),
        ],
    )
    provider = _provider(transport)

    with pytest.raises(ChatProviderError):
        provider.complete((ChatMessage(role=ChatRole.USER, content="q"),))

    assert len(transport.requests) == 1
    assert all(json.loads(request[2])["model"] == _MODEL for request in transport.requests)


def test_input_validation_rejects_bad_message_shapes_before_transport() -> None:
    transport = FakeTransport(outcomes=[_response()])
    provider = _provider(transport)

    for messages in [
        (),
        "not a sequence",
        ("not a message",),
    ]:
        with pytest.raises(ChatInputError):
            provider.complete(messages)  # type: ignore[arg-type]
    assert transport.requests == []


def test_chat_message_and_config_validation() -> None:
    with pytest.raises(ValidationError):
        ChatMessage(role=ChatRole.USER, content="   ")
    with pytest.raises(ValidationError):
        ChatMessage(role="tool", content="x")  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        ChatConfig(request_timeout_seconds=0)
    with pytest.raises(ValidationError):
        ChatConfig(max_tokens=0)
    with pytest.raises(ValidationError):
        ChatConfig(extra_field="x")  # type: ignore[call-arg]


def test_provider_configuration_validation_rejects_insecure_or_missing_values() -> None:
    transport = FakeTransport()

    with pytest.raises(ChatConfigurationError, match="OPENROUTER_API_KEY"):
        _provider(transport, settings=_settings(api_key=None))
    with pytest.raises(ChatConfigurationError, match="HTTPS"):
        _provider(transport, settings=_settings(base_url="http://openrouter.test/api/v1"))
    with pytest.raises(ChatConfigurationError, match="credentials"):
        _provider(
            transport,
            settings=_settings(base_url="https://user:pass@openrouter.test/api/v1"),
        )
    with pytest.raises(ChatConfigurationError, match="model ID"):
        _provider(transport, model_id="bad model")
    with pytest.raises(ChatConfigurationError, match="Settings"):
        OpenRouterChatProvider(settings="not-settings", model_id=_MODEL)  # type: ignore[arg-type]
    assert transport.requests == []


def test_from_selection_reads_persisted_chat_model_offline(tmp_path: Path) -> None:
    store = ModelSelectionStore(tmp_path / "selection.json")
    store.save(ModelSelection(chat_model_id=_MODEL))
    transport = FakeTransport(outcomes=[_response()])

    provider = OpenRouterChatProvider.from_selection(
        _settings(),
        store=store,
        transport=transport,
    )

    assert provider.model_id == _MODEL
    assert provider.complete((ChatMessage(role=ChatRole.USER, content="q"),)).content
    assert transport.requests[0][0] == f"{_BASE_URL}/chat/completions"


def test_from_selection_reports_missing_or_invalid_selection(tmp_path: Path) -> None:
    store = ModelSelectionStore(tmp_path / "selection.json")
    with pytest.raises(ChatConfigurationError, match="no chat model"):
        OpenRouterChatProvider.from_selection(
            _settings(),
            store=store,
            transport=FakeTransport(),
        )

    invalid_path = tmp_path / "invalid-selection.json"
    invalid_path.write_text("{not valid json", encoding="utf-8")
    with pytest.raises(ChatConfigurationError, match="cannot load model selection"):
        OpenRouterChatProvider.from_selection(
            _settings(),
            store=ModelSelectionStore(invalid_path),
            transport=FakeTransport(),
        )


def test_provider_transport_receives_no_extra_calls_for_sequence_values() -> None:
    transport = FakeTransport(outcomes=[_response()])
    provider = _provider(transport)
    messages: Sequence[ChatMessage] = [ChatMessage(role=ChatRole.USER, content="q")]

    response = provider.complete(messages)

    assert response.content == "پاسخ معتبر"
    assert len(transport.requests) == 1
