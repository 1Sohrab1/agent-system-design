"""OpenRouter embedding provider with strict validation and bounded retries.

The provider is independent of the CLI and ingestion pipeline. It accepts an
explicit embedding model id, reads credentials and the base URL from existing
:class:`~study_agent.config.settings.Settings`, and uses an injectable HTTP
transport so every test can run offline.
"""

from __future__ import annotations

import json
import math
import re
import time
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Protocol, Self
from urllib.parse import urlsplit

from pydantic import SecretStr, ValidationError

from study_agent import __version__
from study_agent.catalog.errors import ModelSelectionError
from study_agent.config.model_selection import ModelSelectionStore
from study_agent.config.settings import Settings
from study_agent.embeddings.config import EmbeddingConfig
from study_agent.embeddings.errors import (
    EmbeddingConfigurationError,
    EmbeddingError,
    EmbeddingInputError,
    EmbeddingProviderError,
    EmbeddingResponseError,
)
from study_agent.embeddings.models import (
    EmbeddingBatch,
    EmbeddingUsage,
    EmbeddingVector,
)
from study_agent.embeddings.transport import (
    EmbeddingHttpTransport,
    UrllibEmbeddingTransport,
)

_RETRYABLE_STATUS_CODES = frozenset({408, 429, 500, 502, 503, 504})
_NUMERIC_HEADER = re.compile(r"\d+(?:\.\d+)?")
_INPUT_PATH = Path("<embedding-batch>")


class EmbeddingProvider(Protocol):
    """Convert a batch of texts into validated embedding vectors."""

    def embed(self, texts: Sequence[str]) -> EmbeddingBatch: ...


def _validate_model_id(value: str) -> str:
    if not isinstance(value, str) or not value:
        raise EmbeddingConfigurationError("embedding model ID must be non-empty")
    if value != value.strip():
        raise EmbeddingConfigurationError(
            "embedding model ID must not have surrounding whitespace",
        )
    if any(
        character.isspace() or ord(character) < 32 or ord(character) == 127 for character in value
    ):
        raise EmbeddingConfigurationError(
            "embedding model ID must not contain whitespace or control characters",
        )
    return value


def _validate_base_url(value: str) -> str:
    candidate = value.strip()
    if not candidate:
        raise EmbeddingConfigurationError("OpenRouter base URL must not be empty")

    parts = urlsplit(candidate)
    if parts.scheme != "https":
        raise EmbeddingConfigurationError("OpenRouter base URL must use HTTPS")
    if not parts.hostname:
        raise EmbeddingConfigurationError("OpenRouter base URL must include a host")
    if parts.username is not None or parts.password is not None:
        raise EmbeddingConfigurationError("OpenRouter base URL must not include credentials")
    if parts.query or parts.fragment:
        raise EmbeddingConfigurationError(
            "OpenRouter base URL must not include a query or fragment",
        )
    return candidate.rstrip("/")


def _validate_api_key(api_key: SecretStr | None) -> SecretStr:
    if api_key is None:
        raise EmbeddingConfigurationError("OPENROUTER_API_KEY is not configured")
    secret = api_key.get_secret_value()
    if not secret or secret != secret.strip():
        raise EmbeddingConfigurationError("OPENROUTER_API_KEY is missing or invalid")
    if any(
        character.isspace() or ord(character) < 32 or ord(character) == 127 for character in secret
    ):
        raise EmbeddingConfigurationError("OPENROUTER_API_KEY is missing or invalid")
    return api_key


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


def _input_error(detail: str) -> EmbeddingInputError:
    return EmbeddingInputError(_INPUT_PATH, detail)


class OpenRouterEmbeddingProvider:
    """OpenRouter ``POST /embeddings`` provider."""

    def __init__(
        self,
        *,
        settings: Settings,
        model_id: str,
        config: EmbeddingConfig | None = None,
        transport: EmbeddingHttpTransport | None = None,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        if not isinstance(settings, Settings):
            raise EmbeddingConfigurationError("settings must be a Settings instance")
        if config is not None and not isinstance(config, EmbeddingConfig):
            raise EmbeddingConfigurationError("embedding config must be an EmbeddingConfig")

        self._config = config if config is not None else EmbeddingConfig()
        self._model_id = _validate_model_id(model_id)
        self._base_url = _validate_base_url(settings.openrouter_base_url)
        self._endpoint = f"{self._base_url}/embeddings"
        self._api_key = _validate_api_key(settings.openrouter_api_key)
        self._transport: EmbeddingHttpTransport = (
            transport if transport is not None else UrllibEmbeddingTransport()
        )
        self._sleep_fn = sleep_fn

    @classmethod
    def from_selection(
        cls,
        settings: Settings,
        *,
        config: EmbeddingConfig | None = None,
        store: ModelSelectionStore | None = None,
        transport: EmbeddingHttpTransport | None = None,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> Self:
        """Create a provider using the persisted embedding model selection."""

        resolved_store = store if store is not None else ModelSelectionStore()
        try:
            selection = resolved_store.load()
        except ModelSelectionError as exc:
            raise EmbeddingConfigurationError(
                f"cannot load model selection: {exc.detail}",
            ) from exc
        if selection.embedding_model_id is None:
            raise EmbeddingConfigurationError(
                "no embedding model is selected; select one with the CLI first",
            )
        return cls(
            settings=settings,
            model_id=selection.embedding_model_id,
            config=config,
            transport=transport,
            sleep_fn=sleep_fn,
        )

    @property
    def model_id(self) -> str:
        return self._model_id

    @property
    def provider_name(self) -> str:
        return "openrouter"

    @property
    def endpoint(self) -> str:
        return self._endpoint

    def embed(self, texts: Sequence[str]) -> EmbeddingBatch:
        """Embed one validated batch of texts and restore input order."""

        validated = self._validate_inputs(texts)
        return self._request_batch(validated)

    def embed_texts(self, texts: Sequence[str]) -> EmbeddingBatch:
        """Alias for :meth:`embed`."""

        return self.embed(texts)

    def _validate_inputs(self, texts: Sequence[str]) -> tuple[str, ...]:
        if isinstance(texts, (str, bytes, bytearray, memoryview)) or not isinstance(
            texts,
            Sequence,
        ):
            raise _input_error("input must be a sequence of texts")

        values = tuple(texts)
        if not values:
            raise _input_error("batch must not be empty")
        if len(values) > self._config.batch_size:
            raise _input_error(
                f"batch contains {len(values)} inputs; maximum is {self._config.batch_size}",
            )

        total_chars = 0
        for index, text in enumerate(values):
            if not isinstance(text, str):
                raise _input_error(f"input at index {index} must be a string")
            if not text.strip():
                raise _input_error(
                    f"input at index {index} must not be empty or whitespace-only",
                )
            if len(text) > self._config.max_input_chars:
                raise _input_error(
                    f"input at index {index} exceeds max_input_chars "
                    f"({self._config.max_input_chars})",
                )
            total_chars += len(text)
            if total_chars > self._config.max_batch_chars:
                raise _input_error(
                    f"batch exceeds max_batch_chars ({self._config.max_batch_chars})",
                )
        return values

    def _headers(self) -> dict[str, str]:
        return {
            "Authorization": f"Bearer {self._api_key.get_secret_value()}",
            "Content-Type": "application/json",
            "Accept": "application/json",
            "User-Agent": f"study-agent/{__version__}",
        }

    def _request_body(self, texts: tuple[str, ...]) -> bytes:
        payload = {
            "model": self._model_id,
            "input": list(texts),
            "encoding_format": "float",
        }
        return json.dumps(payload).encode("utf-8")

    def _request_batch(self, texts: tuple[str, ...]) -> EmbeddingBatch:
        body = self._request_body(texts)
        headers = self._headers()
        max_retries = self._config.max_retries

        for attempt in range(max_retries + 1):
            try:
                response = self._transport.post(
                    self._endpoint,
                    headers,
                    body,
                    self._config.request_timeout_seconds,
                )
            except EmbeddingError:
                raise
            except (TimeoutError, ConnectionError, OSError) as exc:
                failure = EmbeddingProviderError(
                    f"network failure ({type(exc).__name__})",
                )
                if attempt >= max_retries:
                    raise failure from exc
                self._sleep_fn(self._backoff_delay(attempt))
                continue
            except Exception as exc:
                raise EmbeddingProviderError(
                    f"transport failure ({type(exc).__name__})",
                ) from exc

            if response.status_code == 200:
                return self._parse_response(response.body, texts)

            failure = self._status_failure(response.status_code)
            if response.status_code in _RETRYABLE_STATUS_CODES and attempt < max_retries:
                delay = self._retry_after_delay(response.headers)
                if delay is None:
                    delay = self._backoff_delay(attempt)
                self._sleep_fn(delay)
                continue
            raise failure

        raise AssertionError("unreachable retry loop")  # pragma: no cover

    def _status_failure(self, status_code: int) -> EmbeddingProviderError:
        if status_code == 400:
            detail = "bad request"
        elif status_code == 401:
            detail = "authentication failed"
        elif status_code == 403:
            detail = "access denied"
        elif status_code == 404:
            detail = "endpoint not found"
        elif status_code == 408:
            detail = "request timed out"
        elif status_code == 429:
            detail = "rate limited"
        elif status_code in _RETRYABLE_STATUS_CODES:
            detail = "provider server error"
        else:
            detail = "unexpected HTTP status"
        return EmbeddingProviderError(detail, status_code=status_code)

    def _backoff_delay(self, retry_index: int) -> float:
        delay = float(self._config.retry_base_seconds) * float(2**retry_index)
        max_delay = float(self._config.retry_max_seconds)
        return min(delay, max_delay)

    def _retry_after_delay(self, headers: Mapping[str, str]) -> float | None:
        raw_value: str | None = None
        for name, header_value in headers.items():
            if name.lower() == "retry-after":
                raw_value = header_value
                break
        if raw_value is None:
            return None
        candidate = raw_value.strip()
        if _NUMERIC_HEADER.fullmatch(candidate) is None:
            return None
        numeric_value = float(candidate)
        if not math.isfinite(numeric_value) or numeric_value < 0:
            return None
        max_delay = float(self._config.retry_max_seconds)
        return min(numeric_value, max_delay)

    def _parse_response(
        self,
        body: bytes,
        texts: tuple[str, ...],
    ) -> EmbeddingBatch:
        try:
            payload: object = json.loads(body.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise EmbeddingResponseError("response is not valid UTF-8 JSON") from exc

        if not isinstance(payload, dict):
            raise EmbeddingResponseError("response body must be a JSON object")

        returned_model = payload.get("model")
        if not isinstance(returned_model, str) or not returned_model:
            raise EmbeddingResponseError("response 'model' must be a non-empty string")
        if returned_model != self._model_id:
            raise EmbeddingResponseError("returned model does not match requested model")

        if "data" not in payload:
            raise EmbeddingResponseError("response is missing the 'data' field")
        data = payload["data"]
        if not isinstance(data, list):
            raise EmbeddingResponseError("response 'data' field must be a list")

        expected = len(texts)
        if len(data) != expected:
            raise EmbeddingResponseError(
                f"expected {expected} embeddings but received {len(data)}",
            )

        vectors_by_index: dict[int, EmbeddingVector] = {}
        for position, item in enumerate(data):
            if not isinstance(item, dict):
                raise EmbeddingResponseError(
                    f"response data[{position}] must be a JSON object",
                )
            if "index" not in item:
                raise EmbeddingResponseError(f"response data[{position}] is missing 'index'")
            index = item["index"]
            if isinstance(index, bool) or not isinstance(index, int):
                raise EmbeddingResponseError(
                    f"response data[{position}].index must be an integer",
                )
            if index < 0 or index >= expected:
                raise EmbeddingResponseError(
                    f"response data[{position}].index is out of range",
                )
            if index in vectors_by_index:
                raise EmbeddingResponseError(f"duplicate response index {index}")
            if "embedding" not in item:
                raise EmbeddingResponseError(
                    f"response data[{position}] is missing 'embedding'",
                )
            try:
                vector = EmbeddingVector.model_validate(item["embedding"])
            except ValidationError as exc:
                raise EmbeddingResponseError(
                    f"response data[{position}].embedding is invalid: {_validation_detail(exc)}",
                ) from exc
            vectors_by_index[index] = vector

        if set(vectors_by_index) != set(range(expected)):
            raise EmbeddingResponseError(
                "response indexes must form a complete permutation of input indexes",
            )

        vectors = tuple(vectors_by_index[index] for index in range(expected))
        dimensions = len(vectors[0].root)
        if any(len(vector.root) != dimensions for vector in vectors):
            raise EmbeddingResponseError("all embedding vectors must have identical dimensions")

        usage = self._parse_usage(payload)
        try:
            return EmbeddingBatch(
                returned_model=returned_model,
                dimensions=dimensions,
                vectors=vectors,
                indexes=tuple(range(expected)),
                usage=usage,
            )
        except ValidationError as exc:
            raise EmbeddingResponseError(
                f"embedding batch is invalid: {_validation_detail(exc)}",
            ) from exc

    def _parse_usage(self, payload: Mapping[str, object]) -> EmbeddingUsage | None:
        if "usage" not in payload or payload["usage"] is None:
            return None
        raw_usage = payload["usage"]
        if not isinstance(raw_usage, dict):
            raise EmbeddingResponseError("response 'usage' must be a JSON object")
        try:
            return EmbeddingUsage.model_validate(raw_usage)
        except ValidationError as exc:
            raise EmbeddingResponseError(
                f"response 'usage' is invalid: {_validation_detail(exc)}",
            ) from exc
