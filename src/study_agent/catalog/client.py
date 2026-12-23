"""OpenRouter model catalog client with an injectable HTTP transport.

Catalog requests are only made when explicitly invoked by the CLI. The client
always requires HTTPS, does not follow redirects (so authorization headers can
never be forwarded to another location), and never logs headers or API keys.
"""

from __future__ import annotations

import http.client
import json
import math
from dataclasses import dataclass
from typing import Generic, Protocol, TypeVar
from urllib.parse import urlsplit

from pydantic import SecretStr, ValidationError

from study_agent import __version__
from study_agent.catalog.errors import (
    ModelCatalogAccessDeniedError,
    ModelCatalogConfigurationError,
    ModelCatalogError,
    ModelCatalogRequestError,
    ModelCatalogResponseError,
)
from study_agent.catalog.models import ChatModel, EmbeddingModel, OpenRouterModel

ModelT = TypeVar("ModelT", bound=OpenRouterModel)


@dataclass(frozen=True)
class SkippedModelEntry:
    """Sanitized diagnostic for one skipped catalog entry."""

    index: int
    model_id: str | None
    detail: str


@dataclass(frozen=True)
class CatalogResult(Generic[ModelT]):
    """Validated catalog entries plus skipped-entry diagnostics."""

    models: tuple[ModelT, ...]
    skipped: tuple[SkippedModelEntry, ...]


@dataclass(frozen=True)
class HttpResponse:
    """Minimal HTTP response returned by a transport."""

    status_code: int
    headers: dict[str, str]
    body: bytes


class HttpTransport(Protocol):
    """Injectable HTTP transport used by the catalog client."""

    def get(
        self,
        url: str,
        headers: dict[str, str],
        timeout: float,
    ) -> HttpResponse: ...


class HttpsTransport:
    """Default stdlib HTTPS transport that never follows redirects."""

    def get(
        self,
        url: str,
        headers: dict[str, str],
        timeout: float,
    ) -> HttpResponse:
        parts = urlsplit(url)
        if parts.scheme != "https" or not parts.hostname:
            raise ModelCatalogConfigurationError("catalog URLs must use HTTPS")

        target = parts.path or "/"
        if parts.query:
            target = f"{target}?{parts.query}"

        connection = http.client.HTTPSConnection(
            parts.hostname,
            parts.port,
            timeout=timeout,
        )
        try:
            connection.request("GET", target, headers=headers)
            response = connection.getresponse()
            body = response.read()
            response_headers = {name.lower(): value for name, value in response.getheaders()}
            return HttpResponse(
                status_code=response.status,
                headers=response_headers,
                body=body,
            )
        except (OSError, http.client.HTTPException) as exc:
            raise ModelCatalogRequestError(
                f"network error ({type(exc).__name__})",
            ) from exc
        finally:
            connection.close()


def _validate_base_url(base_url: str) -> str:
    candidate = base_url.strip()
    if not candidate:
        raise ModelCatalogConfigurationError("base URL must not be empty")

    parts = urlsplit(candidate)
    if parts.scheme != "https":
        raise ModelCatalogConfigurationError("base URL must use HTTPS")
    if not parts.hostname:
        raise ModelCatalogConfigurationError("base URL must include a host")
    if parts.username is not None or parts.password is not None:
        raise ModelCatalogConfigurationError("base URL must not include credentials")
    if parts.query or parts.fragment:
        raise ModelCatalogConfigurationError("base URL must not include a query or fragment")

    return candidate.rstrip("/")


def _sanitize_detail(value: str, *, limit: int = 300) -> str:
    cleaned = "".join(character if character.isprintable() else " " for character in value)
    cleaned = " ".join(cleaned.split())
    if len(cleaned) > limit:
        return cleaned[:limit] + "..."
    return cleaned


def _validation_detail(exc: ValidationError) -> str:
    errors = exc.errors()
    if not errors:
        return "validation failed"
    first = errors[0]
    location = ".".join(str(part) for part in first.get("loc", ()))
    message = str(first.get("msg", "validation failed"))
    detail = f"{location}: {message}" if location else message
    return _sanitize_detail(detail)


def _safe_model_id(item: dict[str, object]) -> str | None:
    raw_id = item.get("id")
    if not isinstance(raw_id, str) or not raw_id or len(raw_id) > 200:
        return None
    if any(not character.isprintable() or character.isspace() for character in raw_id):
        return None
    return raw_id


class OpenRouterModelCatalogClient:
    """Read-only client for OpenRouter chat and embedding model catalogs."""

    def __init__(
        self,
        base_url: str,
        api_key: SecretStr | str | None = None,
        *,
        timeout: float = 30.0,
        transport: HttpTransport | None = None,
    ) -> None:
        self._base_url = _validate_base_url(base_url)
        if api_key is None:
            self._api_key: SecretStr | None = None
        elif isinstance(api_key, SecretStr):
            self._api_key = api_key
        else:
            self._api_key = SecretStr(api_key)

        if not math.isfinite(timeout) or timeout <= 0:
            raise ModelCatalogConfigurationError("timeout must be a positive finite number")
        self._timeout = timeout
        self._transport: HttpTransport = transport if transport is not None else HttpsTransport()

    def fetch_chat_catalog(self) -> CatalogResult[ChatModel]:
        """Fetch the separate chat model catalog from ``GET /models``."""

        payload = self._fetch_json(f"{self._base_url}/models")
        return self._parse_models(payload, ChatModel)

    def fetch_embedding_catalog(self) -> CatalogResult[EmbeddingModel]:
        """Fetch embedding models from ``GET /embeddings/models``."""

        payload = self._fetch_json(f"{self._base_url}/embeddings/models")
        return self._parse_models(payload, EmbeddingModel)

    def fetch_chat_models(self) -> tuple[ChatModel, ...]:
        """Return only valid chat models; use ``fetch_chat_catalog`` for diagnostics."""

        return self.fetch_chat_catalog().models

    def fetch_embedding_models(self) -> tuple[EmbeddingModel, ...]:
        """Return only valid embedding models; use ``fetch_embedding_catalog``."""

        return self.fetch_embedding_catalog().models

    def _headers(self) -> dict[str, str]:
        headers = {
            "Accept": "application/json",
            "User-Agent": f"study-agent/{__version__}",
        }
        if self._api_key is not None:
            headers["Authorization"] = f"Bearer {self._api_key.get_secret_value()}"
        return headers

    def _fetch_json(self, url: str) -> object:
        try:
            response = self._transport.get(url, self._headers(), self._timeout)
        except ModelCatalogError:
            raise
        except Exception as exc:
            raise ModelCatalogRequestError(
                f"transport failure ({type(exc).__name__})",
            ) from exc

        if response.status_code == 403:
            raise ModelCatalogAccessDeniedError()

        if response.status_code != 200:
            raise ModelCatalogRequestError(
                "unexpected HTTP status",
                status_code=response.status_code,
            )

        try:
            return json.loads(response.body.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ModelCatalogResponseError("response is not valid UTF-8 JSON") from exc

    def _parse_models(
        self,
        payload: object,
        model_type: type[ModelT],
    ) -> CatalogResult[ModelT]:
        if not isinstance(payload, dict):
            raise ModelCatalogResponseError("response body must be a JSON object")
        if "data" not in payload:
            raise ModelCatalogResponseError("response is missing the 'data' field")
        items = payload["data"]
        if not isinstance(items, list):
            raise ModelCatalogResponseError("response 'data' field must be a list")

        models: list[ModelT] = []
        skipped: list[SkippedModelEntry] = []
        seen_ids: set[str] = set()
        for index, item in enumerate(items):
            if not isinstance(item, dict):
                skipped.append(
                    SkippedModelEntry(
                        index=index,
                        model_id=None,
                        detail="model entry must be a JSON object",
                    ),
                )
                continue
            try:
                model = model_type.model_validate(item)
            except ValidationError as exc:
                skipped.append(
                    SkippedModelEntry(
                        index=index,
                        model_id=_safe_model_id(item),
                        detail=_validation_detail(exc),
                    ),
                )
                continue
            if model.id in seen_ids:
                skipped.append(
                    SkippedModelEntry(
                        index=index,
                        model_id=model.id,
                        detail="duplicate model id",
                    ),
                )
                continue
            seen_ids.add(model.id)
            models.append(model)
        return CatalogResult(models=tuple(models), skipped=tuple(skipped))
