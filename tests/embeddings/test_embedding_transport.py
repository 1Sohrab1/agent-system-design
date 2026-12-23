from __future__ import annotations

import http.client
import io
import urllib.error
import urllib.request
from email.message import Message
from typing import Any

import pytest

import study_agent.embeddings.transport as transport_module
from study_agent.embeddings import (
    MAX_RESPONSE_BYTES,
    EmbeddingConfigurationError,
    EmbeddingResponseError,
    UrllibEmbeddingTransport,
)
from study_agent.embeddings.transport import _NoRedirectHandler

_URL = "https://openrouter.test/api/v1/embeddings"


class FakeResponse:
    def __init__(
        self,
        status: int,
        body: object,
        headers: dict[str, str] | None = None,
    ) -> None:
        self.status = status
        self.body = body
        self.headers: Any = headers if headers is not None else {}
        self.closed = False
        self.read_limits: list[int] = []

    def getcode(self) -> int:
        return self.status

    def read(self, limit: int = -1) -> object:
        self.read_limits.append(limit)
        if isinstance(self.body, bytes) and limit >= 0:
            return self.body[:limit]
        return self.body

    def close(self) -> None:
        self.closed = True


class FakeOpener:
    def __init__(self, outcome: object) -> None:
        self.outcome = outcome
        self.requests: list[tuple[urllib.request.Request, float]] = []

    def open(self, request: urllib.request.Request, timeout: float) -> Any:
        self.requests.append((request, timeout))
        if isinstance(self.outcome, Exception):
            raise self.outcome
        return self.outcome


def test_default_transport_posts_and_closes_response(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    response = FakeResponse(
        200,
        b'{"ok":true}',
        {"Content-Type": "application/json", "X-Test": "value"},
    )
    opener = FakeOpener(response)
    captured_handlers: list[object] = []

    def fake_build_opener(*handlers: object) -> FakeOpener:
        captured_handlers.extend(handlers)
        return opener

    monkeypatch.setattr(urllib.request, "build_opener", fake_build_opener)
    transport = UrllibEmbeddingTransport()

    result = transport.post(
        _URL,
        {
            "Authorization": "Bearer test-secret",
            "Content-Type": "application/json",
            "Accept": "application/json",
        },
        b'{"model":"m","input":["x"],"encoding_format":"float"}',
        12.5,
    )

    assert len(captured_handlers) == 1
    assert isinstance(captured_handlers[0], _NoRedirectHandler)
    assert result.status_code == 200
    assert result.headers == {"content-type": "application/json", "x-test": "value"}
    assert result.body == b'{"ok":true}'
    assert response.closed
    assert response.read_limits == [MAX_RESPONSE_BYTES + 1]

    request, timeout = opener.requests[0]
    assert timeout == 12.5
    assert request.full_url == _URL
    assert request.get_method() == "POST"
    assert request.data == b'{"model":"m","input":["x"],"encoding_format":"float"}'
    headers = {name.lower(): value for name, value in request.headers.items()}
    assert headers["authorization"] == "Bearer test-secret"
    assert headers["content-type"] == "application/json"
    assert headers["accept"] == "application/json"


def test_redirect_handler_refuses_to_follow_redirects() -> None:
    handler = _NoRedirectHandler()

    assert (
        handler.redirect_request(
            None,
            None,
            302,
            "Found",
            {},
            "https://other.test/steal",
        )
        is None
    )


def test_default_transport_returns_http_error_response_and_closes_body() -> None:
    headers = Message()
    headers["Content-Type"] = "application/json"
    headers["Retry-After"] = "2"
    body = io.BytesIO(b'{"error":"hidden"}')
    error = urllib.error.HTTPError(_URL, 429, "Too Many Requests", headers, body)
    opener = FakeOpener(error)
    transport = UrllibEmbeddingTransport(opener=opener)  # type: ignore[arg-type]

    result = transport.post(_URL, {}, b"{}", 5.0)

    assert result.status_code == 429
    assert result.headers["content-type"] == "application/json"
    assert result.headers["retry-after"] == "2"
    assert result.body == b'{"error":"hidden"}'
    assert body.closed


def test_default_transport_bounds_response_body_and_closes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(transport_module, "MAX_RESPONSE_BYTES", 8)
    response = FakeResponse(200, b"123456789")
    transport = UrllibEmbeddingTransport(opener=FakeOpener(response))  # type: ignore[arg-type]

    with pytest.raises(EmbeddingResponseError, match="exceeds maximum size"):
        transport.post(_URL, {}, b"{}", 5.0)

    assert response.closed
    assert response.read_limits == [9]


def test_default_transport_rejects_non_bytes_body_and_closes() -> None:
    response = FakeResponse(200, "not bytes")
    transport = UrllibEmbeddingTransport(opener=FakeOpener(response))  # type: ignore[arg-type]

    with pytest.raises(EmbeddingResponseError, match="not bytes"):
        transport.post(_URL, {}, b"{}", 5.0)

    assert response.closed


@pytest.mark.parametrize("url", ["http://openrouter.test/api/v1/embeddings", "https://"])
def test_default_transport_rejects_non_https_before_opening(url: str) -> None:
    opener = FakeOpener(FakeResponse(200, b"{}"))
    transport = UrllibEmbeddingTransport(opener=opener)  # type: ignore[arg-type]

    with pytest.raises(EmbeddingConfigurationError, match="must use HTTPS"):
        transport.post(url, {}, b"{}", 5.0)

    assert opener.requests == []


def test_default_transport_converts_url_timeout_to_timeout_error() -> None:
    opener = FakeOpener(
        urllib.error.URLError(TimeoutError("internal timeout detail")),
    )
    transport = UrllibEmbeddingTransport(opener=opener)  # type: ignore[arg-type]

    with pytest.raises(TimeoutError, match="timed out") as error:
        transport.post(_URL, {}, b"{}", 5.0)

    assert "internal timeout detail" not in str(error.value)


@pytest.mark.parametrize(
    "failure",
    [
        urllib.error.URLError("dns failure with secret detail"),
        OSError("socket secret detail"),
        http.client.HTTPException("protocol secret detail"),
    ],
)
def test_default_transport_converts_network_failures_safely(
    failure: Exception,
) -> None:
    opener = FakeOpener(failure)
    transport = UrllibEmbeddingTransport(opener=opener)  # type: ignore[arg-type]

    with pytest.raises(ConnectionError, match="network failure") as error:
        transport.post(_URL, {}, b"{}", 5.0)

    assert "secret detail" not in str(error.value)
