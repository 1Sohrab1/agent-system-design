"""Minimal HTTPS transport for OpenRouter embedding requests.

The transport uses only the Python standard library. It never follows redirects
(so bearer credentials cannot be forwarded to another location), bounds the
size of response bodies, and always closes response objects.
"""

from __future__ import annotations

import http.client
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any, Protocol
from urllib.parse import urlsplit

from study_agent.embeddings.errors import (
    EmbeddingConfigurationError,
    EmbeddingResponseError,
)

MAX_RESPONSE_BYTES = 8 * 1024 * 1024


@dataclass(frozen=True)
class EmbeddingHttpResponse:
    """Minimal HTTP response returned by an embedding transport."""

    status_code: int
    headers: dict[str, str]
    body: bytes


class EmbeddingHttpTransport(Protocol):
    """Injectable HTTP transport for embedding requests."""

    def post(
        self,
        url: str,
        headers: dict[str, str],
        body: bytes,
        timeout: float,
    ) -> EmbeddingHttpResponse: ...


class _NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Refuse all redirects instead of following them."""

    def redirect_request(
        self,
        req: Any,
        fp: Any,
        code: int,
        msg: Any,
        headers: Any,
        newurl: str,
    ) -> Any:
        return None


def _header_map(headers: Any) -> dict[str, str]:
    items = getattr(headers, "items", None)
    if not callable(items):
        return {}
    return {str(name).lower(): str(value) for name, value in items()}


def _read_bounded(stream: Any) -> bytes:
    data = stream.read(MAX_RESPONSE_BYTES + 1)
    if not isinstance(data, (bytes, bytearray)):
        raise EmbeddingResponseError("response body is not bytes")
    body = bytes(data)
    if len(body) > MAX_RESPONSE_BYTES:
        raise EmbeddingResponseError(
            f"response body exceeds maximum size of {MAX_RESPONSE_BYTES} bytes",
        )
    return body


class UrllibEmbeddingTransport:
    """Default HTTPS transport built on :mod:`urllib.request`."""

    def __init__(
        self,
        *,
        opener: urllib.request.OpenerDirector | None = None,
    ) -> None:
        if opener is not None:
            self._opener = opener
        else:
            self._opener = urllib.request.build_opener(_NoRedirectHandler())

    def post(
        self,
        url: str,
        headers: dict[str, str],
        body: bytes,
        timeout: float,
    ) -> EmbeddingHttpResponse:
        parts = urlsplit(url)
        if parts.scheme != "https" or not parts.hostname:
            raise EmbeddingConfigurationError("embedding requests must use HTTPS")

        request = urllib.request.Request(
            url=url,
            data=body,
            headers=headers,
            method="POST",
        )
        try:
            response = self._opener.open(request, timeout=timeout)
        except urllib.error.HTTPError as exc:
            try:
                status_code = exc.code
                response_headers = _header_map(exc.headers)
                response_body = _read_bounded(exc)
                return EmbeddingHttpResponse(
                    status_code=status_code,
                    headers=response_headers,
                    body=response_body,
                )
            finally:
                exc.close()
        except urllib.error.URLError as exc:
            reason = exc.reason
            if isinstance(reason, TimeoutError):
                raise TimeoutError("embedding request timed out") from exc
            raise ConnectionError(
                f"embedding network failure ({type(reason).__name__})",
            ) from exc
        except TimeoutError:
            raise
        except (OSError, http.client.HTTPException) as exc:
            raise ConnectionError(
                f"embedding network failure ({type(exc).__name__})",
            ) from exc

        try:
            status = response.getcode()
            if not isinstance(status, int):
                raise ConnectionError("embedding response did not include a status code")
            return EmbeddingHttpResponse(
                status_code=status,
                headers=_header_map(response.headers),
                body=_read_bounded(response),
            )
        finally:
            response.close()
