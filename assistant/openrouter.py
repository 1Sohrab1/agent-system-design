"""OpenRouter client creation, conversation history, and model calls."""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Literal

import httpx

from assistant.errors import OpenRouterServiceError, translate_api_error
from assistant.prompts import SYSTEM_PROMPT

Role = Literal["user", "assistant"]

#: Upper bound on history messages sent per request, to keep token usage in check.
MAX_HISTORY_MESSAGES = 12
_REQUEST_TIMEOUT_SECONDS = 120.0
_TEMPERATURE = 0.2

_CHAT_PATH = "/chat/completions"


@dataclass(frozen=True, slots=True)
class ChatMessage:
    """A single turn in the conversation."""

    role: Role
    text: str


def create_client(
    api_key: str,
    *,
    base_url: str,
    transport: httpx.BaseTransport | None = None,
) -> httpx.Client:
    """Create an HTTP client with bounded request settings for OpenRouter."""
    return httpx.Client(
        base_url=base_url,
        headers={"Authorization": f"Bearer {api_key}"},
        transport=transport,
        timeout=_REQUEST_TIMEOUT_SECONDS,
    )


def trim_history(history: Sequence[ChatMessage]) -> list[ChatMessage]:
    """Bound history to the newest messages, always starting at a user turn."""
    trimmed = list(history[-MAX_HISTORY_MESSAGES:])
    while trimmed and trimmed[0].role == "assistant":
        trimmed.pop(0)
    return trimmed


def build_contents(
    document_text: str,
    history: Sequence[ChatMessage],
    question: str,
) -> list[dict[str, Any]]:
    """Assemble OpenRouter messages: system, document, bounded history, question."""
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {
            "role": "user",
            "content": ("متن سند:\n" + document_text + "\n---\nمتن سند بالا تنها منبع پاسخ است."),
        },
    ]
    for message in trim_history(history):
        messages.append({"role": message.role, "content": message.text})
    messages.append({"role": "user", "content": question})
    return messages


def _extract_content(payload: dict[str, Any]) -> str:
    choices = payload.get("choices")
    if not isinstance(choices, list) or not choices:
        raise OpenRouterServiceError("سرویس پاسخ متنی برنگرداند. لطفاً دوباره تلاش کنید.")
    message = choices[0].get("message")
    if not isinstance(message, dict):
        raise OpenRouterServiceError("ساختار پاسخ سرویس نامعتبر بود.")
    content = message.get("content")
    if content is None:
        raise OpenRouterServiceError("مدل پاسخ متنی برنگرداند. لطفاً دوباره تلاش کنید.")
    if not isinstance(content, str) or not content.strip():
        raise OpenRouterServiceError("مدل پاسخ متنی برنگرداند. لطفاً دوباره تلاش کنید.")
    return content.strip()


def _raise_for_status(response: httpx.Response) -> None:
    try:
        response.raise_for_status()
    except httpx.HTTPStatusError as error:
        raise OpenRouterServiceError(translate_api_error(error)) from error


def ask_question(
    client: httpx.Client,
    *,
    model: str,
    document_text: str,
    history: Sequence[ChatMessage],
    question: str,
) -> str:
    """Send the question with document context and return the Persian answer."""
    payload = {
        "model": model,
        "messages": build_contents(document_text, history, question),
        "temperature": _TEMPERATURE,
    }
    try:
        response = client.post(_CHAT_PATH, json=payload)
    except httpx.TransportError as error:
        raise OpenRouterServiceError(translate_api_error(error)) from error
    _raise_for_status(response)
    try:
        payload_body = response.json()
    except ValueError as error:
        raise OpenRouterServiceError("پاسخ نامعتبر از سرویس دریافت شد.") from error
    if not isinstance(payload_body, dict):
        raise OpenRouterServiceError("ساختار پاسخ سرویس نامعتبر بود.")
    return _extract_content(payload_body)
