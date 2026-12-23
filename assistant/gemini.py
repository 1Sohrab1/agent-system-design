"""Gemini client creation, conversation history, and model calls."""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

import httpx
from google import genai
from google.genai import errors as genai_errors
from google.genai import types

from assistant.errors import GeminiServiceError, translate_api_error
from assistant.prompts import SYSTEM_PROMPT

Role = Literal["user", "assistant"]

#: Upper bound on history messages sent per request, to keep token usage in check.
MAX_HISTORY_MESSAGES = 12
_REQUEST_TIMEOUT_MS = 120_000
_TEMPERATURE = 0.2


@dataclass(frozen=True, slots=True)
class ChatMessage:
    """A single turn in the conversation."""

    role: Role
    text: str


def create_client(api_key: str, *, timeout_ms: int = _REQUEST_TIMEOUT_MS) -> genai.Client:
    """Create a Gemini client with a bounded request timeout."""
    return genai.Client(
        api_key=api_key,
        http_options=types.HttpOptions(timeout=timeout_ms),
    )


def trim_history(history: Sequence[ChatMessage]) -> list[ChatMessage]:
    """Bound history to the newest messages, always starting at a user turn."""
    trimmed = list(history[-MAX_HISTORY_MESSAGES:])
    while trimmed and trimmed[0].role == "assistant":
        trimmed.pop(0)
    return trimmed


def build_contents(
    file_uri: str,
    mime_type: str,
    history: Sequence[ChatMessage],
    question: str,
) -> list[types.Content]:
    """Assemble request contents: document first, then bounded history, then the question."""
    contents: list[types.Content] = [
        types.Content(
            role="user",
            parts=[types.Part.from_uri(file_uri=file_uri, mime_type=mime_type)],
        )
    ]
    for message in trim_history(history):
        role = "user" if message.role == "user" else "model"
        contents.append(types.Content(role=role, parts=[types.Part(text=message.text)]))
    contents.append(types.Content(role="user", parts=[types.Part(text=question)]))
    return contents


def ask_question(
    client: genai.Client,
    *,
    model: str,
    file_uri: str,
    mime_type: str,
    history: Sequence[ChatMessage],
    question: str,
) -> str:
    """Send the question with document context and return the Persian answer."""
    contents = build_contents(file_uri, mime_type, history, question)
    config = types.GenerateContentConfig(
        system_instruction=SYSTEM_PROMPT,
        temperature=_TEMPERATURE,
    )
    try:
        response = client.models.generate_content(
            model=model,
            contents=contents,
            config=config,
        )
    except (genai_errors.APIError, httpx.TransportError) as error:
        raise GeminiServiceError(translate_api_error(error)) from error
    answer = response.text
    if answer is None or not answer.strip():
        raise GeminiServiceError("مدل پاسخ متنی برنگرداند. لطفاً دوباره تلاش کنید.")
    return answer.strip()
