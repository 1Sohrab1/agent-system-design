"""OpenRouter chat completion provider with strict validation and no retries.

The provider is independent of retrieval and CLI concerns. It reads credentials,
the HTTPS base URL, and the selected chat model from existing application state,
and accepts an injectable HTTP transport so tests run fully offline. A request is
attempted at most once: there is no hidden retry, fallback, or model switching.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from typing import Protocol, Self
from urllib.parse import urlsplit

from pydantic import SecretStr, ValidationError

from study_agent import __version__
from study_agent.catalog.errors import ModelSelectionError
from study_agent.chat.config import ChatConfig
from study_agent.chat.errors import (
    ChatConfigurationError,
    ChatError,
    ChatInputError,
    ChatProviderError,
    ChatResponseError,
    ChatTimeoutError,
)
from study_agent.chat.models import ChatMessage, ChatResponse, ChatUsage
from study_agent.chat.transport import ChatHttpResponse, ChatHttpTransport, UrllibChatTransport
from study_agent.config.model_selection import ModelSelectionStore
from study_agent.config.settings import Settings
from study_agent.embeddings.errors import (
    EmbeddingConfigurationError,
    EmbeddingError,
    EmbeddingResponseError,
)


class ChatProvider(Protocol):
    """Generate one validated chat completion from validated messages."""

    def complete(self, messages: Sequence[ChatMessage]) -> ChatResponse: ...


def _validate_model_id(value: str) -> str:
    if not isinstance(value, str) or not value:
        raise ChatConfigurationError("chat model ID must be non-empty")
    if value != value.strip():
        raise ChatConfigurationError("chat model ID must not have surrounding whitespace")
    if any(
        character.isspace() or ord(character) < 32 or ord(character) == 127 for character in value
    ):
        raise ChatConfigurationError(
            "chat model ID must not contain whitespace or control characters",
        )
    return value


def _validate_base_url(value: str) -> str:
    candidate = value.strip()
    if not candidate:
        raise ChatConfigurationError("OpenRouter base URL must not be empty")

    parts = urlsplit(candidate)
    if parts.scheme != "https":
        raise ChatConfigurationError("OpenRouter base URL must use HTTPS")
    if not parts.hostname:
        raise ChatConfigurationError("OpenRouter base URL must include a host")
    if parts.username is not None or parts.password is not None:
        raise ChatConfigurationError("OpenRouter base URL must not include credentials")
    if parts.query or parts.fragment:
        raise ChatConfigurationError(
            "OpenRouter base URL must not include a query or fragment",
        )
    return candidate.rstrip("/")


def _validate_api_key(api_key: SecretStr | None) -> SecretStr:
    if api_key is None:
        raise ChatConfigurationError("OPENROUTER_API_KEY is not configured")
    secret = api_key.get_secret_value()
    if not secret or secret != secret.strip():
        raise ChatConfigurationError("OPENROUTER_API_KEY is missing or invalid")
    if any(
        character.isspace() or ord(character) < 32 or ord(character) == 127 for character in secret
    ):
        raise ChatConfigurationError("OPENROUTER_API_KEY is missing or invalid")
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


class OpenRouterChatProvider:
    """OpenRouter ``POST /chat/completions`` provider."""

    def __init__(
        self,
        *,
        settings: Settings,
        model_id: str,
        config: ChatConfig | None = None,
        transport: ChatHttpTransport | None = None,
    ) -> None:
        if not isinstance(settings, Settings):
            raise ChatConfigurationError("settings must be a Settings instance")
        if config is not None and not isinstance(config, ChatConfig):
            raise ChatConfigurationError("chat config must be a ChatConfig instance")

        self._config = config if config is not None else ChatConfig()
        self._model_id = _validate_model_id(model_id)
        self._base_url = _validate_base_url(settings.openrouter_base_url)
        self._endpoint = f"{self._base_url}/chat/completions"
        self._api_key = _validate_api_key(settings.openrouter_api_key)
        self._transport: ChatHttpTransport = (
            transport if transport is not None else UrllibChatTransport()
        )

    @classmethod
    def from_selection(
        cls,
        settings: Settings,
        *,
        config: ChatConfig | None = None,
        store: ModelSelectionStore | None = None,
        transport: ChatHttpTransport | None = None,
    ) -> Self:
        """Create a provider using the persisted chat model selection."""

        resolved_store = store if store is not None else ModelSelectionStore()
        try:
            selection = resolved_store.load()
        except ModelSelectionError as exc:
            raise ChatConfigurationError(
                f"cannot load model selection: {exc.detail}",
            ) from exc
        if selection.chat_model_id is None:
            raise ChatConfigurationError(
                "no chat model is selected; select one with the CLI first",
            )
        return cls(
            settings=settings,
            model_id=selection.chat_model_id,
            config=config,
            transport=transport,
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

    def complete(self, messages: Sequence[ChatMessage]) -> ChatResponse:
        """Send one validated chat request and parse one validated response."""

        validated = self._validate_messages(messages)
        body = self._request_body(validated)
        headers = self._headers()

        try:
            response = self._transport.post(
                self._endpoint,
                headers,
                body,
                self._config.request_timeout_seconds,
            )
        except ChatError:
            raise
        except TimeoutError as exc:
            raise ChatTimeoutError("request timed out") from exc
        except (ConnectionError, OSError) as exc:
            raise ChatProviderError(f"network failure ({type(exc).__name__})") from exc
        except EmbeddingConfigurationError as exc:
            raise ChatConfigurationError("chat request transport configuration is invalid") from exc
        except EmbeddingResponseError as exc:
            raise ChatResponseError(exc.detail) from exc
        except EmbeddingError as exc:
            raise ChatProviderError(f"transport failure ({type(exc).__name__})") from exc
        except Exception as exc:
            raise ChatProviderError(f"transport failure ({type(exc).__name__})") from exc

        return self._handle_response(response)

    def _validate_messages(self, messages: Sequence[ChatMessage]) -> tuple[ChatMessage, ...]:
        if isinstance(messages, (str, bytes, bytearray, memoryview)) or not isinstance(
            messages,
            Sequence,
        ):
            raise ChatInputError("messages must be a sequence of ChatMessage instances")

        values = tuple(messages)
        if not values:
            raise ChatInputError("messages must not be empty")
        for index, message in enumerate(values):
            if not isinstance(message, ChatMessage):
                raise ChatInputError(f"message at index {index} must be a ChatMessage")
        return values

    def _headers(self) -> dict[str, str]:
        return {
            "Authorization": f"Bearer {self._api_key.get_secret_value()}",
            "Content-Type": "application/json",
            "Accept": "application/json",
            "User-Agent": f"study-agent/{__version__}",
        }

    def _request_body(self, messages: tuple[ChatMessage, ...]) -> bytes:
        payload = {
            "model": self._model_id,
            "messages": [
                {"role": message.role.value, "content": message.content} for message in messages
            ],
            "max_tokens": self._config.max_tokens,
        }
        return json.dumps(payload).encode("utf-8")

    def _handle_response(self, response: ChatHttpResponse) -> ChatResponse:
        status_code = getattr(response, "status_code", None)
        if isinstance(status_code, bool) or not isinstance(status_code, int):
            raise ChatResponseError("transport returned an invalid HTTP status code")

        if status_code != 200:
            raise self._status_failure(status_code)

        body = getattr(response, "body", None)
        if not isinstance(body, (bytes, bytearray)):
            raise ChatResponseError("response body is not bytes")
        return self._parse_response(bytes(body))

    def _status_failure(self, status_code: int) -> ChatProviderError:
        if status_code == 400:
            detail = "bad request"
        elif status_code == 401:
            detail = "authentication failed"
        elif status_code == 403:
            detail = "access denied"
        elif status_code == 404:
            detail = "endpoint not found"
        elif status_code == 408:
            return ChatTimeoutError("request timed out", status_code=status_code)
        elif status_code == 429:
            detail = "rate limited"
        elif 500 <= status_code <= 599:
            detail = "provider server error"
        else:
            detail = "unexpected HTTP status"
        return ChatProviderError(detail, status_code=status_code)

    def _parse_response(self, body: bytes) -> ChatResponse:
        try:
            payload: object = json.loads(body.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ChatResponseError("response is not valid UTF-8 JSON") from exc

        if not isinstance(payload, dict):
            raise ChatResponseError("response body must be a JSON object")

        returned_model = payload.get("model")
        if not isinstance(returned_model, str) or not returned_model.strip():
            raise ChatResponseError("response 'model' must be a non-empty string")
        if returned_model != self._model_id:
            raise ChatResponseError("returned model does not match requested model")

        if "choices" not in payload:
            raise ChatResponseError("response is missing the 'choices' field")
        choices = payload["choices"]
        if not isinstance(choices, list):
            raise ChatResponseError("response 'choices' field must be a list")
        if not choices:
            raise ChatResponseError("response 'choices' field must not be empty")
        if len(choices) != 1:
            raise ChatResponseError("response must contain exactly one choice")

        choice = choices[0]
        if not isinstance(choice, dict):
            raise ChatResponseError("response choices[0] must be a JSON object")
        if "index" not in choice:
            raise ChatResponseError("response choices[0] is missing 'index'")
        index = choice["index"]
        if isinstance(index, bool) or not isinstance(index, int) or index != 0:
            raise ChatResponseError("response choices[0].index must be the integer 0")

        if "message" not in choice:
            raise ChatResponseError("response choices[0] is missing 'message'")
        message = choice["message"]
        if not isinstance(message, dict):
            raise ChatResponseError("response choices[0].message must be a JSON object")
        role = message.get("role")
        if role != "assistant":
            raise ChatResponseError("response choices[0].message.role must be 'assistant'")
        if "content" not in message:
            raise ChatResponseError("response choices[0].message is missing 'content'")
        content = message["content"]
        if not isinstance(content, str) or not content.strip():
            raise ChatResponseError(
                "response choices[0].message.content must be a non-empty string",
            )

        finish_reason = choice.get("finish_reason")
        if finish_reason is not None and (
            not isinstance(finish_reason, str) or not finish_reason.strip()
        ):
            raise ChatResponseError(
                "response choices[0].finish_reason must be a non-empty string or null",
            )

        usage = self._parse_usage(payload)
        try:
            return ChatResponse(
                returned_model=returned_model,
                content=content,
                finish_reason=finish_reason,
                usage=usage,
            )
        except ValidationError as exc:
            raise ChatResponseError(
                f"chat response is invalid: {_validation_detail(exc)}",
            ) from exc

    def _parse_usage(self, payload: Mapping[str, object]) -> ChatUsage | None:
        if "usage" not in payload or payload["usage"] is None:
            return None
        raw_usage = payload["usage"]
        if not isinstance(raw_usage, dict):
            raise ChatResponseError("response 'usage' must be a JSON object")
        try:
            return ChatUsage.model_validate(raw_usage)
        except ValidationError as exc:
            raise ChatResponseError(
                f"response 'usage' is invalid: {_validation_detail(exc)}",
            ) from exc
