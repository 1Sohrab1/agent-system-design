from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pytest
from pydantic import SecretStr

from study_agent.config import ModelSelectionStore, Settings
from study_agent.embeddings import (
    EmbeddingBatch,
    EmbeddingConfig,
    EmbeddingConfigurationError,
    EmbeddingHttpResponse,
    EmbeddingInputError,
    EmbeddingProviderError,
    EmbeddingResponseError,
    EmbeddingUsage,
    EmbeddingVector,
    OpenRouterEmbeddingProvider,
)

_BASE_URL = "https://openrouter.test/api/v1"
_MODEL = "nvidia/nemotron-3.5-embed-1b:free"
_API_KEY = "super-secret-embedding-key"
_DEFAULT_API_KEY = SecretStr(_API_KEY)


@dataclass
class FakeTransport:
    outcomes: list[EmbeddingHttpResponse | Exception] = field(default_factory=list)
    requests: list[tuple[str, dict[str, str], bytes, float]] = field(default_factory=list)

    def post(
        self,
        url: str,
        headers: dict[str, str],
        body: bytes,
        timeout: float,
    ) -> EmbeddingHttpResponse:
        self.requests.append((url, dict(headers), body, timeout))
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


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
    model: str = _MODEL,
    data: object | None = None,
    usage: object | None = None,
    status_code: int = 200,
    headers: dict[str, str] | None = None,
) -> EmbeddingHttpResponse:
    payload: dict[str, object] = {
        "id": "embedding-response",
        "object": "list",
        "model": model,
        "data": data if data is not None else [{"index": 0, "embedding": [0.1, 0.2]}],
    }
    if usage is not None:
        payload["usage"] = usage
    return EmbeddingHttpResponse(
        status_code=status_code,
        headers=headers if headers is not None else {"content-type": "application/json"},
        body=json.dumps(payload).encode("utf-8"),
    )


def _raw_response(
    body: bytes,
    *,
    status_code: int = 200,
    headers: dict[str, str] | None = None,
) -> EmbeddingHttpResponse:
    return EmbeddingHttpResponse(
        status_code=status_code,
        headers=headers if headers is not None else {"content-type": "application/json"},
        body=body,
    )


def _provider(
    transport: FakeTransport,
    *,
    config: EmbeddingConfig | None = None,
    sleeps: list[float] | None = None,
    settings: Settings | None = None,
    model_id: str = _MODEL,
) -> OpenRouterEmbeddingProvider:
    resolved_sleeps = sleeps if sleeps is not None else []
    return OpenRouterEmbeddingProvider(
        settings=settings if settings is not None else _settings(),
        model_id=model_id,
        config=config if config is not None else EmbeddingConfig(max_retries=0),
        transport=transport,
        sleep_fn=resolved_sleeps.append,
    )


def test_single_item_request_headers_payload_and_response() -> None:
    transport = FakeTransport(
        outcomes=[
            _response(
                data=[{"object": "embedding", "index": 0, "embedding": [0.1, 0.2, 0.3]}],
                usage={"prompt_tokens": 2, "total_tokens": 2},
            ),
        ],
    )
    config = EmbeddingConfig(max_retries=0, request_timeout_seconds=12.5)
    provider = _provider(transport, config=config)

    batch = provider.embed(["hello"])

    assert isinstance(batch, EmbeddingBatch)
    assert batch.returned_model == _MODEL
    assert batch.dimensions == 3
    assert batch.vectors == (EmbeddingVector([0.1, 0.2, 0.3]),)
    assert batch.indexes == (0,)
    assert batch.usage == EmbeddingUsage(prompt_tokens=2, total_tokens=2)
    assert provider.model_id == _MODEL
    assert provider.endpoint == f"{_BASE_URL}/embeddings"

    assert len(transport.requests) == 1
    url, headers, body, timeout = transport.requests[0]
    assert url == f"{_BASE_URL}/embeddings"
    assert headers["Authorization"] == f"Bearer {_API_KEY}"
    assert headers["Content-Type"] == "application/json"
    assert headers["Accept"] == "application/json"
    assert timeout == 12.5
    assert json.loads(body) == {
        "model": _MODEL,
        "input": ["hello"],
        "encoding_format": "float",
    }


def test_provider_identity_is_openrouter_and_read_only() -> None:
    provider = _provider(FakeTransport())

    assert provider.provider_name == "openrouter"
    with pytest.raises(AttributeError):
        provider.provider_name = "other"  # type: ignore[misc]


def test_multi_item_batch_restores_input_order_using_response_indexes() -> None:
    transport = FakeTransport(
        outcomes=[
            _response(
                data=[
                    {"index": 2, "embedding": [0.5, 0.6]},
                    {"index": 0, "embedding": [0.1, 0.2]},
                    {"index": 1, "embedding": [0.3, 0.4]},
                ],
            ),
        ],
    )
    provider = _provider(transport)

    batch = provider.embed(["first", "second", "third"])

    assert [vector.root for vector in batch.vectors] == [
        (0.1, 0.2),
        (0.3, 0.4),
        (0.5, 0.6),
    ]
    assert batch.indexes == (0, 1, 2)
    assert batch.dimensions == 2
    assert json.loads(transport.requests[0][2])["input"] == ["first", "second", "third"]


def test_embed_texts_alias_sends_same_request() -> None:
    transport = FakeTransport(outcomes=[_response()])
    provider = _provider(transport)

    batch = provider.embed_texts(["hello"])

    assert batch.vectors == (EmbeddingVector([0.1, 0.2]),)
    assert len(transport.requests) == 1


def test_missing_usage_is_optional() -> None:
    transport = FakeTransport(outcomes=[_response()])
    provider = _provider(transport)

    batch = provider.embed(["hello"])

    assert batch.usage is None


def test_from_selection_reads_persisted_embedding_model_id(tmp_path: Path) -> None:
    selected_model = "selected/provider-embedding:free"
    store = ModelSelectionStore(tmp_path / "model_selection.json")
    store.select_chat_model("selected/chat:free")
    store.select_embedding_model(selected_model)
    transport = FakeTransport(
        outcomes=[
            _response(
                model=selected_model,
                data=[{"index": 0, "embedding": [0.5]}],
            ),
        ],
    )

    provider = OpenRouterEmbeddingProvider.from_selection(
        _settings(),
        config=EmbeddingConfig(max_retries=0),
        store=store,
        transport=transport,
    )
    provider.embed(["hello"])

    assert provider.model_id == selected_model
    assert json.loads(transport.requests[0][2])["model"] == selected_model


def test_from_selection_rejects_missing_or_invalid_selection(tmp_path: Path) -> None:
    empty_store = ModelSelectionStore(tmp_path / "missing.json")
    transport = FakeTransport()
    with pytest.raises(EmbeddingConfigurationError, match="no embedding model is selected"):
        OpenRouterEmbeddingProvider.from_selection(
            _settings(),
            store=empty_store,
            transport=transport,
        )
    assert transport.requests == []

    malformed = tmp_path / "malformed.json"
    malformed.write_text('{"embedding_model_id": 123}', encoding="utf-8")
    with pytest.raises(EmbeddingConfigurationError, match="cannot load model selection"):
        OpenRouterEmbeddingProvider.from_selection(
            _settings(),
            store=ModelSelectionStore(malformed),
            transport=transport,
        )
    assert transport.requests == []


@pytest.mark.parametrize("api_key", [None, SecretStr(""), SecretStr("   ")])
def test_missing_or_empty_api_key_is_rejected_before_requests(
    api_key: SecretStr | None,
) -> None:
    transport = FakeTransport()
    with pytest.raises(EmbeddingConfigurationError, match="OPENROUTER_API_KEY"):
        _provider(transport, settings=_settings(api_key=api_key))
    assert transport.requests == []


@pytest.mark.parametrize(
    "api_key",
    [" leading", "trailing ", "has space", "line\nbreak", "tab\tkey"],
)
def test_malformed_api_key_is_rejected_without_leaking_value(api_key: str) -> None:
    transport = FakeTransport()
    with pytest.raises(EmbeddingConfigurationError) as error:
        _provider(transport, settings=_settings(api_key=SecretStr(api_key)))

    assert api_key not in str(error.value)
    assert "Bearer" not in str(error.value)
    assert transport.requests == []


@pytest.mark.parametrize(
    "base_url",
    [
        "",
        "http://openrouter.test/api/v1",
        "https://",
        "https://user:pass@openrouter.test/api/v1",
        "https://openrouter.test/api/v1?x=1",
        "https://openrouter.test/api/v1#fragment",
    ],
)
def test_invalid_base_url_is_rejected_before_requests(base_url: str) -> None:
    transport = FakeTransport()
    with pytest.raises(EmbeddingConfigurationError):
        _provider(transport, settings=_settings(base_url=base_url))
    assert transport.requests == []


@pytest.mark.parametrize(
    "model_id",
    ["", " ", " leading", "trailing ", "has space", "line\nbreak", "tab\tid"],
)
def test_invalid_model_id_is_rejected_before_requests(model_id: str) -> None:
    transport = FakeTransport()
    with pytest.raises(EmbeddingConfigurationError):
        _provider(transport, model_id=model_id)
    assert transport.requests == []


def test_input_validation_rejects_empty_batch_and_non_sequence() -> None:
    transport = FakeTransport()
    provider = _provider(transport)

    with pytest.raises(EmbeddingInputError, match="batch must not be empty"):
        provider.embed([])

    with pytest.raises(EmbeddingInputError, match="sequence of texts"):
        provider.embed("not a batch")

    with pytest.raises(EmbeddingInputError, match="must be a string"):
        provider.embed(["valid", 123])  # type: ignore[list-item]

    assert transport.requests == []


@pytest.mark.parametrize("texts", [[""], ["   "], ["\n\t "], ["ok", "  \n\t"]])
def test_input_validation_rejects_empty_or_whitespace_only_texts(
    texts: list[str],
) -> None:
    transport = FakeTransport()
    provider = _provider(transport)

    with pytest.raises(EmbeddingInputError, match="empty or whitespace-only") as error:
        provider.embed(texts)

    assert error.value.path == Path("<embedding-batch>")
    assert transport.requests == []


def test_input_validation_enforces_batch_size_limit() -> None:
    transport = FakeTransport()
    config = EmbeddingConfig(
        batch_size=2,
        max_input_chars=100,
        max_batch_chars=100,
        max_retries=0,
    )
    provider = _provider(transport, config=config)

    with pytest.raises(EmbeddingInputError, match="batch contains 3 inputs; maximum is 2"):
        provider.embed(["a", "b", "c"])

    assert transport.requests == []


def test_input_validation_enforces_per_input_character_limit() -> None:
    transport = FakeTransport()
    config = EmbeddingConfig(
        batch_size=4,
        max_input_chars=5,
        max_batch_chars=20,
        max_retries=0,
    )
    provider = _provider(transport, config=config)

    with pytest.raises(EmbeddingInputError, match="index 1 exceeds max_input_chars"):
        provider.embed(["12345", "123456"])

    assert transport.requests == []


def test_input_validation_enforces_total_batch_character_limit() -> None:
    transport = FakeTransport()
    config = EmbeddingConfig(
        batch_size=4,
        max_input_chars=6,
        max_batch_chars=10,
        max_retries=0,
    )
    provider = _provider(transport, config=config)

    with pytest.raises(EmbeddingInputError, match="exceeds max_batch_chars"):
        provider.embed(["123456", "12345"])

    assert transport.requests == []


def test_inputs_at_limits_are_accepted_without_truncation() -> None:
    transport = FakeTransport(
        outcomes=[
            _response(
                data=[
                    {"index": 0, "embedding": [0.1]},
                    {"index": 1, "embedding": [0.2]},
                ],
            ),
        ],
    )
    config = EmbeddingConfig(
        batch_size=2,
        max_input_chars=5,
        max_batch_chars=10,
        max_retries=0,
    )
    provider = _provider(transport, config=config)
    texts = ["abcde", "fghij"]

    provider.embed(texts)

    assert json.loads(transport.requests[0][2])["input"] == texts


@pytest.mark.parametrize("status_code", [400, 401, 403])
def test_non_retryable_http_errors_make_one_request_without_leaks(
    status_code: int,
) -> None:
    raw_body = json.dumps(
        {
            "error": "raw-provider-error-body-secret",
            "authorization": f"Bearer {_API_KEY}",
        },
    ).encode("utf-8")
    transport = FakeTransport(
        outcomes=[_raw_response(raw_body, status_code=status_code)],
    )
    sleeps: list[float] = []
    provider = _provider(
        transport,
        config=EmbeddingConfig(max_retries=3),
        sleeps=sleeps,
    )

    with pytest.raises(EmbeddingProviderError) as error:
        provider.embed(["hello"])

    assert error.value.status_code == status_code
    assert f"HTTP {status_code}" in str(error.value)
    assert _API_KEY not in str(error.value)
    assert "raw-provider-error-body-secret" not in str(error.value)
    assert "Bearer" not in str(error.value)
    assert "Authorization" not in str(error.value)
    assert len(transport.requests) == 1
    assert sleeps == []


def test_retryable_http_errors_retry_until_success() -> None:
    for status_code in (408, 429, 500, 502, 503, 504):
        transport = FakeTransport(
            outcomes=[
                _raw_response(b'{"error":"transient"}', status_code=status_code),
                _response(),
            ],
        )
        sleeps: list[float] = []
        config = EmbeddingConfig(
            max_retries=1,
            retry_base_seconds=0.25,
            retry_max_seconds=5.0,
        )
        provider = _provider(transport, config=config, sleeps=sleeps)

        batch = provider.embed(["hello"])

        assert batch.vectors == (EmbeddingVector([0.1, 0.2]),)
        assert len(transport.requests) == 2
        assert sleeps == [0.25]


def test_max_retries_three_allows_at_most_four_attempts() -> None:
    transport = FakeTransport(
        outcomes=[_raw_response(b"{}", status_code=503) for _ in range(4)],
    )
    sleeps: list[float] = []
    provider = _provider(
        transport,
        config=EmbeddingConfig(
            max_retries=3,
            retry_base_seconds=1.0,
            retry_max_seconds=10.0,
        ),
        sleeps=sleeps,
    )

    with pytest.raises(EmbeddingProviderError) as error:
        provider.embed(["hello"])

    assert error.value.status_code == 503
    assert len(transport.requests) == 4
    assert sleeps == [1.0, 2.0, 4.0]


def test_zero_retries_makes_one_attempt() -> None:
    transport = FakeTransport(outcomes=[_raw_response(b"{}", status_code=429)])
    sleeps: list[float] = []
    provider = _provider(
        transport,
        config=EmbeddingConfig(max_retries=0),
        sleeps=sleeps,
    )

    with pytest.raises(EmbeddingProviderError) as error:
        provider.embed(["hello"])

    assert error.value.status_code == 429
    assert len(transport.requests) == 1
    assert sleeps == []


@pytest.mark.parametrize(
    ("headers", "expected_delay"),
    [
        ({"Retry-After": "3"}, 3.0),
        ({"retry-after": " 2 "}, 2.0),
        ({"Retry-After": "0.5"}, 0.5),
        ({"Retry-After": "0"}, 0.0),
        ({"Retry-After": "999"}, 10.0),
        ({"Retry-After": "not-a-number"}, 1.0),
        ({"Retry-After": "1e2"}, 1.0),
        ({"Retry-After": "-2"}, 1.0),
        ({"Retry-After": "nan"}, 1.0),
        ({"Retry-After": "inf"}, 1.0),
    ],
)
def test_retry_after_is_parsed_and_clamped(
    headers: dict[str, str],
    expected_delay: float,
) -> None:
    transport = FakeTransport(
        outcomes=[
            _response(status_code=429, headers=headers),
            _response(),
        ],
    )
    sleeps: list[float] = []
    provider = _provider(
        transport,
        config=EmbeddingConfig(
            max_retries=1,
            retry_base_seconds=1.0,
            retry_max_seconds=10.0,
        ),
        sleeps=sleeps,
    )

    provider.embed(["hello"])

    assert sleeps == [expected_delay]
    assert len(transport.requests) == 2


@pytest.mark.parametrize(
    "failure",
    [TimeoutError("timed out"), ConnectionError("refused"), OSError("network down")],
)
def test_transient_network_failures_retry_then_succeed(
    failure: Exception,
) -> None:
    transport = FakeTransport(outcomes=[failure, _response()])
    sleeps: list[float] = []
    provider = _provider(
        transport,
        config=EmbeddingConfig(
            max_retries=1,
            retry_base_seconds=0.5,
            retry_max_seconds=10.0,
        ),
        sleeps=sleeps,
    )

    batch = provider.embed(["hello"])

    assert batch.vectors == (EmbeddingVector([0.1, 0.2]),)
    assert len(transport.requests) == 2
    assert sleeps == [0.5]


def test_exhausted_timeout_is_retried_and_redacted() -> None:
    transport = FakeTransport(
        outcomes=[
            TimeoutError(f"secret timeout message {_API_KEY}"),
            TimeoutError(f"secret timeout message {_API_KEY}"),
            TimeoutError(f"secret timeout message {_API_KEY}"),
        ],
    )
    sleeps: list[float] = []
    provider = _provider(
        transport,
        config=EmbeddingConfig(
            max_retries=2,
            retry_base_seconds=1.0,
            retry_max_seconds=10.0,
        ),
        sleeps=sleeps,
    )

    with pytest.raises(EmbeddingProviderError, match="network failure") as error:
        provider.embed(["hello"])

    assert error.value.status_code is None
    assert _API_KEY not in str(error.value)
    assert len(transport.requests) == 3
    assert sleeps == [1.0, 2.0]


def test_unexpected_transport_failure_is_not_retried_or_exposed() -> None:
    transport = FakeTransport(
        outcomes=[RuntimeError(f"raw transport detail {_API_KEY}")],
    )
    sleeps: list[float] = []
    provider = _provider(
        transport,
        config=EmbeddingConfig(max_retries=3),
        sleeps=sleeps,
    )

    with pytest.raises(EmbeddingProviderError, match="transport failure") as error:
        provider.embed(["hello"])

    assert _API_KEY not in str(error.value)
    assert "raw transport detail" not in str(error.value)
    assert len(transport.requests) == 1
    assert sleeps == []


@pytest.mark.parametrize(
    "body",
    [
        b"not json",
        b"\xff\xfe",
        json.dumps([]).encode("utf-8"),
        json.dumps({"model": _MODEL}).encode("utf-8"),
        json.dumps({"model": _MODEL, "data": {}}).encode("utf-8"),
        json.dumps({"model": _MODEL, "data": [{"index": 0, "embedding": [0.1]}]}).encode(
            "utf-8",
        ),
    ],
)
def test_malformed_response_bodies_are_rejected_without_retry(body: bytes) -> None:
    transport = FakeTransport(outcomes=[_raw_response(body)])
    sleeps: list[float] = []
    provider = _provider(
        transport,
        config=EmbeddingConfig(max_retries=3),
        sleeps=sleeps,
    )

    with pytest.raises(EmbeddingResponseError) as error:
        provider.embed(["one", "two"] if b'"data": [{"index": 0' in body else ["hello"])

    assert len(transport.requests) == 1
    assert sleeps == []
    assert _API_KEY not in str(error.value)


@pytest.mark.parametrize(
    ("data", "match"),
    [
        (["not-an-object"], "must be a JSON object"),
        ([{"embedding": [0.1]}], "missing 'index'"),
        ([{"index": True, "embedding": [0.1]}], "index must be an integer"),
        ([{"index": "0", "embedding": [0.1]}], "index must be an integer"),
        ([{"index": 0.0, "embedding": [0.1]}], "index must be an integer"),
        ([{"index": -1, "embedding": [0.1]}], "index is out of range"),
        ([{"index": 1, "embedding": [0.1]}], "index is out of range"),
        ([{"index": 0}], "missing 'embedding'"),
        ([{"index": 0, "embedding": []}], "must not be empty"),
        ([{"index": 0, "embedding": "not-a-vector"}], "sequence of numbers"),
        ([{"index": 0, "embedding": [True]}], "values must be numbers"),
        ([{"index": 0, "embedding": [None]}], "values must be numbers"),
        ([{"index": 0, "embedding": [float("nan")]}], "finite"),
        ([{"index": 0, "embedding": [float("inf")]}], "finite"),
    ],
)
def test_invalid_data_items_are_rejected(
    data: object,
    match: str,
) -> None:
    body = json.dumps(
        {
            "model": _MODEL,
            "data": data,
            "marker": "raw-provider-body-secret",
        },
    ).encode("utf-8")
    transport = FakeTransport(outcomes=[_raw_response(body)])
    provider = _provider(
        transport,
        config=EmbeddingConfig(max_retries=3),
    )

    with pytest.raises(EmbeddingResponseError, match=match) as error:
        provider.embed(["hello"])

    assert "raw-provider-body-secret" not in str(error.value)
    assert len(transport.requests) == 1


def test_wrong_number_of_vectors_is_rejected() -> None:
    transport = FakeTransport(
        outcomes=[
            _response(
                data=[
                    {"index": 0, "embedding": [0.1]},
                    {"index": 1, "embedding": [0.2]},
                ],
            ),
        ],
    )
    provider = _provider(transport)

    with pytest.raises(EmbeddingResponseError, match="expected 1 embeddings but received 2"):
        provider.embed(["hello"])


def test_duplicate_response_indexes_are_rejected() -> None:
    transport = FakeTransport(
        outcomes=[
            _response(
                data=[
                    {"index": 0, "embedding": [0.1]},
                    {"index": 0, "embedding": [0.2]},
                ],
            ),
        ],
    )
    provider = _provider(transport)

    with pytest.raises(EmbeddingResponseError, match="duplicate response index 0"):
        provider.embed(["one", "two"])


def test_inconsistent_vector_dimensions_are_rejected() -> None:
    transport = FakeTransport(
        outcomes=[
            _response(
                data=[
                    {"index": 0, "embedding": [0.1]},
                    {"index": 1, "embedding": [0.2, 0.3]},
                ],
            ),
        ],
    )
    provider = _provider(transport)

    with pytest.raises(
        EmbeddingResponseError,
        match="all embedding vectors must have identical dimensions",
    ):
        provider.embed(["one", "two"])


@pytest.mark.parametrize("returned_model", [None, "", 123, "other/model"])
def test_missing_or_unexpected_returned_model_is_rejected(
    returned_model: object,
) -> None:
    payload: dict[str, object] = {
        "data": [{"index": 0, "embedding": [0.1]}],
    }
    if returned_model is not None:
        payload["model"] = returned_model
    transport = FakeTransport(
        outcomes=[_raw_response(json.dumps(payload).encode("utf-8"))],
    )
    provider = _provider(transport)

    with pytest.raises(EmbeddingResponseError, match="model"):
        provider.embed(["hello"])


@pytest.mark.parametrize(
    "usage",
    [
        "not-an-object",
        {"prompt_tokens": "1"},
        {"prompt_tokens": -1},
        {"prompt_tokens": 10, "total_tokens": 9},
    ],
)
def test_malformed_usage_is_rejected(usage: object) -> None:
    payload: dict[str, object] = {
        "model": _MODEL,
        "data": [{"index": 0, "embedding": [0.1]}],
        "usage": usage,
    }
    transport = FakeTransport(
        outcomes=[_raw_response(json.dumps(payload).encode("utf-8"))],
    )
    provider = _provider(transport)

    with pytest.raises(EmbeddingResponseError, match="usage"):
        provider.embed(["hello"])


def test_response_validation_error_details_do_not_include_input_values() -> None:
    body = json.dumps(
        {
            "model": _MODEL,
            "data": [
                {
                    "index": 0,
                    "embedding": ["raw-embedding-secret-value"],
                },
            ],
        },
    ).encode("utf-8")
    transport = FakeTransport(outcomes=[_raw_response(body)])
    provider = _provider(transport)

    with pytest.raises(EmbeddingResponseError) as error:
        provider.embed(["hello"])

    assert "raw-embedding-secret-value" not in str(error.value)
    assert _API_KEY not in str(error.value)


def test_provider_protocol_shape_accepts_sequence_inputs() -> None:
    transport = FakeTransport(outcomes=[_response()])
    provider = _provider(transport)

    def call(provider_instance: Any, texts: Sequence[str]) -> EmbeddingBatch:
        result: EmbeddingBatch = provider_instance.embed(texts)
        return result

    assert call(provider, ["hello"]).vectors == (EmbeddingVector([0.1, 0.2]),)
