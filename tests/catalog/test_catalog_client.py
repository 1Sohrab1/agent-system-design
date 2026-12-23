from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass, field

import pytest
from pydantic import SecretStr

from study_agent.catalog import (
    HttpResponse,
    HttpsTransport,
    ModelCatalogAccessDeniedError,
    ModelCatalogConfigurationError,
    ModelCatalogRequestError,
    ModelCatalogResponseError,
    OpenRouterModelCatalogClient,
)

_BASE_URL = "https://openrouter.test/api/v1"
_CHAT_URL = f"{_BASE_URL}/models"
_EMBEDDING_URL = f"{_BASE_URL}/embeddings/models"


@dataclass
class FakeTransport:
    responses: dict[str, HttpResponse] = field(default_factory=dict)
    requests: list[tuple[str, dict[str, str], float]] = field(default_factory=list)

    def get(
        self,
        url: str,
        headers: dict[str, str],
        timeout: float,
    ) -> HttpResponse:
        self.requests.append((url, dict(headers), timeout))
        return self.responses[url]


def _json_response(payload: object, status_code: int = 200) -> HttpResponse:
    return HttpResponse(
        status_code=status_code,
        headers={"content-type": "application/json"},
        body=json.dumps(payload).encode("utf-8"),
    )


def _chat_payload() -> dict[str, object]:
    return {
        "data": [
            {
                "id": "acme/chat-one",
                "name": "Chat One",
                "description": "First model",
                "context_length": 8192,
                "pricing": {"prompt": "0", "completion": "0", "request": "0"},
                "architecture": {"modality": "text->text"},
            },
            {
                "id": "beta/chat-two",
                "name": "Chat Two",
                "pricing": {"prompt": "0.000005", "completion": "0.000015"},
            },
        ],
    }


def _embedding_payload() -> dict[str, object]:
    return {
        "data": [
            {
                "id": "acme/embed-one",
                "name": "Embed One",
                "pricing": {"prompt": "0"},
            },
        ],
    }


def test_fetch_chat_models_uses_chat_endpoint_and_validates() -> None:
    transport = FakeTransport(responses={_CHAT_URL: _json_response(_chat_payload())})
    client = OpenRouterModelCatalogClient(_BASE_URL, transport=transport)

    models = client.fetch_chat_models()

    assert [model.id for model in models] == ["acme/chat-one", "beta/chat-two"]
    assert models[0].free_status == "free"
    assert models[0].provider == "acme"
    assert models[0].context_length == 8192
    assert models[1].free_status == "paid"
    assert len(transport.requests) == 1
    url, headers, timeout = transport.requests[0]
    assert url == _CHAT_URL
    assert headers["Accept"] == "application/json"
    assert "Authorization" not in headers
    assert timeout == 30.0


def test_fetch_embedding_models_uses_separate_endpoint() -> None:
    chat_with_embedding_like_entry = {
        "data": [
            {
                "id": "acme/embed-one",
                "name": "Wrong Catalog",
                "pricing": {"prompt": "0"},
            },
        ],
    }
    transport = FakeTransport(
        responses={
            _CHAT_URL: _json_response(chat_with_embedding_like_entry),
            _EMBEDDING_URL: _json_response(_embedding_payload()),
        },
    )
    client = OpenRouterModelCatalogClient(_BASE_URL, transport=transport)

    chat_models = client.fetch_chat_models()
    embedding_models = client.fetch_embedding_models()

    assert [model.id for model in chat_models] == ["acme/embed-one"]
    assert chat_models[0].free_status == "unknown"
    assert [model.id for model in embedding_models] == ["acme/embed-one"]
    assert embedding_models[0].free_status == "free"
    assert [request[0] for request in transport.requests] == [_CHAT_URL, _EMBEDDING_URL]


def test_authorization_header_is_sent_but_never_exposed_in_errors() -> None:
    secret = "super-secret-catalog-key"
    transport = FakeTransport(
        responses={_CHAT_URL: _json_response({"error": "bad"}, status_code=500)},
    )
    client = OpenRouterModelCatalogClient(
        _BASE_URL,
        SecretStr(secret),
        transport=transport,
    )

    with pytest.raises(ModelCatalogRequestError) as error:
        client.fetch_chat_models()

    assert transport.requests[0][1]["Authorization"] == f"Bearer {secret}"
    assert secret not in str(error.value)
    assert secret not in repr(error.value)
    assert error.value.status_code == 500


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
def test_invalid_base_urls_are_rejected_before_requests(base_url: str) -> None:
    transport = FakeTransport()

    with pytest.raises(ModelCatalogConfigurationError):
        OpenRouterModelCatalogClient(base_url, transport=transport)

    assert transport.requests == []


@pytest.mark.parametrize("timeout", [0.0, -1.0, float("inf"), float("nan")])
def test_invalid_timeout_is_rejected(timeout: float) -> None:
    with pytest.raises(ModelCatalogConfigurationError):
        OpenRouterModelCatalogClient(_BASE_URL, timeout=timeout, transport=FakeTransport())


def test_redirects_are_not_followed_and_surface_as_request_errors() -> None:
    transport = FakeTransport(
        responses={
            _CHAT_URL: HttpResponse(
                status_code=302,
                headers={"location": "https://other.test/steal"},
                body=b"",
            ),
        },
    )
    client = OpenRouterModelCatalogClient(
        _BASE_URL,
        "test-key",
        transport=transport,
    )

    with pytest.raises(ModelCatalogRequestError) as error:
        client.fetch_chat_models()

    assert error.value.status_code == 302
    assert len(transport.requests) == 1
    assert "test-key" not in str(error.value)


def test_https_transport_does_not_follow_redirects(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[tuple[str, dict[str, str]]] = []

    class FakeResponse:
        status = 302

        def read(self) -> bytes:
            return b""

        def getheaders(self) -> list[tuple[str, str]]:
            return [("Location", "https://other.test/")]

    class FakeConnection:
        def __init__(self, host: str, port: int | None, timeout: float) -> None:
            assert host == "openrouter.test"
            assert port is None
            assert timeout == 12.0

        def request(self, method: str, target: str, headers: dict[str, str]) -> None:
            calls.append((target, headers))

        def getresponse(self) -> FakeResponse:
            return FakeResponse()

        def close(self) -> None:
            pass

    monkeypatch.setattr("http.client.HTTPSConnection", FakeConnection)

    response = HttpsTransport().get(
        "https://openrouter.test/api/v1/models",
        {"Authorization": "Bearer test-key"},
        12.0,
    )

    assert response.status_code == 302
    assert calls == [
        ("/api/v1/models", {"Authorization": "Bearer test-key"}),
    ]


def test_https_transport_rejects_non_https_url() -> None:
    with pytest.raises(ModelCatalogConfigurationError, match="HTTPS"):
        HttpsTransport().get("http://openrouter.test/api/v1/models", {}, 5.0)


@pytest.mark.parametrize(
    ("body", "status_code"),
    [
        (b"not json", 200),
        (b"\xff\xfe", 200),
        (_json_response([]).body, 200),
        (_json_response({}).body, 200),
        (_json_response({"data": {}}).body, 200),
        (b"{}", 429),
        (b"{}", 204),
    ],
)
def test_malformed_or_error_responses_raise_typed_errors(
    body: bytes,
    status_code: int,
) -> None:
    transport = FakeTransport(
        responses={
            _CHAT_URL: HttpResponse(
                status_code=status_code,
                headers={},
                body=body,
            ),
        },
    )
    client = OpenRouterModelCatalogClient(_BASE_URL, transport=transport)

    expected_error = ModelCatalogRequestError if status_code != 200 else ModelCatalogResponseError
    with pytest.raises(expected_error):
        client.fetch_chat_models()


def test_empty_catalog_is_valid() -> None:
    transport = FakeTransport(responses={_EMBEDDING_URL: _json_response({"data": []})})
    client = OpenRouterModelCatalogClient(_BASE_URL, transport=transport)

    assert client.fetch_embedding_models() == ()


def test_transport_exception_becomes_request_error_without_leaking_headers() -> None:
    class FailingTransport:
        def get(
            self,
            url: str,
            headers: Mapping[str, str],
            timeout: float,
        ) -> HttpResponse:
            raise RuntimeError(f"transport failed with {headers['Authorization']}")

    client = OpenRouterModelCatalogClient(
        _BASE_URL,
        "transport-secret",
        transport=FailingTransport(),
    )

    with pytest.raises(ModelCatalogRequestError) as error:
        client.fetch_chat_models()

    assert "transport-secret" not in str(error.value)


_REALISTIC_OVERRIDES_PRICING: dict[str, object] = {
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
            "input_cache_read": "0",
            "input_cache_write": "0",
        },
        {
            "utc_start": "2026-01-01T00:00:00Z",
            "utc_end": "2026-01-02T00:00:00Z",
            "utc_days": "mon-fri",
            "prompt": "0",
            "completion": "0",
        },
    ],
}


def test_chat_catalog_parses_realistic_pricing_overrides_array() -> None:
    payload = {
        "data": [
            {
                "id": "acme/override-chat",
                "name": "Override Chat",
                "context_length": 131072,
                "pricing": _REALISTIC_OVERRIDES_PRICING,
                "architecture": {"modality": "text->text"},
            },
            {
                "id": "acme/free-chat:free",
                "name": "Free Chat",
                "pricing": {
                    "prompt": "0",
                    "completion": "0",
                    "request": "0",
                    "internal_reasoning": "0",
                },
            },
        ],
    }
    transport = FakeTransport(responses={_CHAT_URL: _json_response(payload)})
    client = OpenRouterModelCatalogClient(_BASE_URL, transport=transport)

    result = client.fetch_chat_catalog()

    assert result.skipped == ()
    assert [model.id for model in result.models] == [
        "acme/override-chat",
        "acme/free-chat:free",
    ]
    assert result.models[0].free_status == "conditional"
    assert not result.models[0].is_free
    assert result.models[0].pricing is not None
    assert len(result.models[0].pricing.overrides) == 2
    assert result.models[1].is_free_variant
    assert result.models[1].is_free


def test_embedding_catalog_parses_and_filters_conditional_pricing() -> None:
    payload = {
        "data": [
            {
                "id": "acme/override-embed",
                "name": "Override Embed",
                "pricing": {
                    "prompt": "0",
                    "overrides": [{"min_prompt_tokens": 1000, "prompt": "0.00001"}],
                },
            },
            {
                "id": "acme/free-embed",
                "name": "Free Embed",
                "pricing": {"prompt": "0"},
            },
        ],
    }
    transport = FakeTransport(responses={_EMBEDDING_URL: _json_response(payload)})
    client = OpenRouterModelCatalogClient(_BASE_URL, transport=transport)

    result = client.fetch_embedding_catalog()

    assert result.skipped == ()
    assert [model.id for model in result.models] == [
        "acme/override-embed",
        "acme/free-embed",
    ]
    assert result.models[0].free_status == "conditional"
    assert result.models[1].is_free


def test_malformed_entries_are_skipped_with_sanitized_diagnostics() -> None:
    payload = {
        "data": [
            {
                "id": "acme/valid-chat",
                "name": "Valid Chat",
                "pricing": {"prompt": "0", "completion": "0"},
            },
            "not-an-object",
            {"name": "Missing Id"},
            {
                "id": "acme/broken-pricing",
                "pricing": {
                    "prompt": "0",
                    "completion": {"not": "a price"},
                    "overrides": [{"prompt": True}],
                },
            },
            {"id": "bad id", "pricing": {"prompt": "0", "completion": "0"}},
            {
                "id": "acme/valid-chat",
                "pricing": {"prompt": "0", "completion": "0"},
            },
        ],
    }
    transport = FakeTransport(responses={_CHAT_URL: _json_response(payload)})
    client = OpenRouterModelCatalogClient(_BASE_URL, transport=transport)

    result = client.fetch_chat_catalog()

    assert [model.id for model in result.models] == ["acme/valid-chat"]
    assert [entry.index for entry in result.skipped] == [1, 2, 3, 4, 5]
    assert result.skipped[0].model_id is None
    assert "JSON object" in result.skipped[0].detail
    assert result.skipped[1].model_id is None
    assert "id" in result.skipped[1].detail
    assert result.skipped[2].model_id == "acme/broken-pricing"
    assert "pricing" in result.skipped[2].detail
    assert result.skipped[3].model_id is None
    assert "id" in result.skipped[3].detail
    assert result.skipped[4].model_id == "acme/valid-chat"
    assert "duplicate" in result.skipped[4].detail
    for entry in result.skipped:
        assert "\n" not in entry.detail
        assert "\r" not in entry.detail
        assert len(entry.detail) <= 304


def test_malformed_nested_override_reports_field_without_raw_value() -> None:
    payload = {
        "data": [
            {
                "id": "acme/bad-override",
                "pricing": {
                    "prompt": "0",
                    "completion": "0",
                    "overrides": [
                        {"min_prompt_tokens": 1000, "prompt": {"secret": "body-value"}},
                    ],
                },
            },
        ],
    }
    transport = FakeTransport(responses={_CHAT_URL: _json_response(payload)})
    client = OpenRouterModelCatalogClient(_BASE_URL, transport=transport)

    result = client.fetch_chat_catalog()

    assert result.models == ()
    assert len(result.skipped) == 1
    skipped = result.skipped[0]
    assert skipped.model_id == "acme/bad-override"
    assert "override" in skipped.detail
    assert "prompt" in skipped.detail
    assert "secret" not in skipped.detail
    assert "body-value" not in skipped.detail


def test_fetch_chat_models_convenience_returns_valid_models_only() -> None:
    payload = {
        "data": [
            {
                "id": "acme/valid-chat",
                "pricing": {"prompt": "0", "completion": "0"},
            },
            {"id": "acme/broken", "pricing": {"prompt": "0", "completion": "oops"}},
        ],
    }
    transport = FakeTransport(responses={_CHAT_URL: _json_response(payload)})
    client = OpenRouterModelCatalogClient(_BASE_URL, transport=transport)

    models = client.fetch_chat_models()

    assert [model.id for model in models] == ["acme/valid-chat"]


def test_http_403_reports_access_denied_once_without_retry_or_secret_body() -> None:
    secret_key = "forbidden-test-key"
    raw_body = json.dumps(
        {"error": "forbidden-body-secret", "authorization": f"Bearer {secret_key}"},
    ).encode("utf-8")
    transport = FakeTransport(
        responses={
            _CHAT_URL: HttpResponse(
                status_code=403,
                headers={"content-type": "application/json"},
                body=raw_body,
            ),
        },
    )
    client = OpenRouterModelCatalogClient(_BASE_URL, secret_key, transport=transport)

    with pytest.raises(ModelCatalogAccessDeniedError) as error:
        client.fetch_chat_catalog()

    assert error.value.status_code == 403
    assert "HTTP 403" in str(error.value)
    assert "denied" in str(error.value).lower()
    assert secret_key not in str(error.value)
    assert "forbidden-body-secret" not in str(error.value)
    assert len(transport.requests) == 1
    assert transport.requests[0][1]["Authorization"] == f"Bearer {secret_key}"
