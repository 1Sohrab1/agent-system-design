"""Conversation history and OpenRouter request construction tests."""

import json

import httpx
import pytest

from assistant.errors import OpenRouterServiceError
from assistant.openrouter import (
    MAX_HISTORY_MESSAGES,
    ChatMessage,
    ask_question,
    build_contents,
    create_client,
    trim_history,
)

BASE_URL = "https://openrouter.ai/api/v1"


def _messages(count: int) -> list[ChatMessage]:
    """Build alternating user/assistant messages, starting with a user turn."""
    return [
        ChatMessage(role="user" if index % 2 == 0 else "assistant", text=f"m{index}")
        for index in range(count)
    ]


def _client(
    response: httpx.Response,
    *,
    capture: list[httpx.Request] | None = None,
    transport_error: Exception | None = None,
) -> httpx.Client:
    def handler(request: httpx.Request) -> httpx.Response:
        if capture is not None:
            capture.append(request)
        if transport_error is not None:
            raise transport_error
        return response

    return httpx.Client(
        base_url=BASE_URL,
        headers={"Authorization": "Bearer test-key"},
        transport=httpx.MockTransport(handler),
    )


def _success() -> httpx.Response:
    return httpx.Response(200, json={"id": "test", "choices": [{"message": {"content": "پاسخ"}}]})


def test_trim_history_keeps_short_history_unchanged() -> None:
    history = _messages(4)

    assert trim_history(history) == history


def test_trim_history_bounds_length() -> None:
    trimmed = trim_history(_messages(2 * MAX_HISTORY_MESSAGES + 10))

    assert 0 < len(trimmed) <= MAX_HISTORY_MESSAGES
    assert trimmed[0].role == "user"


def test_trim_history_starts_at_user_turn() -> None:
    history = [
        ChatMessage(role="assistant", text="a0"),
        ChatMessage(role="user", text="u1"),
        ChatMessage(role="assistant", text="a1"),
    ]

    trimmed = trim_history(history)

    assert [message.text for message in trimmed] == ["u1", "a1"]


def test_trim_history_of_empty_history() -> None:
    assert trim_history([]) == []


def test_build_contents_includes_document_history_and_question() -> None:
    history = _messages(4)

    contents = build_contents("متن سند", history, "سؤال من")

    assert len(contents) == 7  # system + document + 4 history turns + question
    assert contents[0]["role"] == "system"
    assert "متن سند" in contents[1]["content"]
    assert [content["role"] for content in contents[2:-1]] == [
        "user",
        "assistant",
        "user",
        "assistant",
    ]
    assert contents[-1] == {"role": "user", "content": "سؤال من"}


def test_build_contents_bounds_history() -> None:
    contents = build_contents("s", _messages(50), "q")

    assert len(contents) <= 2 + MAX_HISTORY_MESSAGES + 1


def test_build_contents_without_history() -> None:
    contents = build_contents("s", [], "q")

    assert len(contents) == 3
    assert contents[-1] == {"role": "user", "content": "q"}


def test_ask_question_sends_openrouter_request() -> None:
    capture: list[httpx.Request] = []
    client = _client(_success(), capture=capture)

    answer = ask_question(
        client,
        model="test/model",
        document_text="متن سند",
        history=[],
        question="سؤال",
    )

    assert answer == "پاسخ"
    assert len(capture) == 1
    request = capture[0]
    assert request.method == "POST"
    assert str(request.url) == f"{BASE_URL}/chat/completions"
    assert request.headers["authorization"] == "Bearer test-key"
    assert request.headers["content-type"] == "application/json"
    body = json.loads(request.content)
    assert body["model"] == "test/model"
    assert body["messages"][0]["role"] == "system"
    assert body["messages"][-1] == {"role": "user", "content": "سؤال"}


def test_ask_question_uses_created_client_headers() -> None:
    transport = httpx.MockTransport(
        lambda request: httpx.Response(200, json={"choices": [{"message": {"content": "ok"}}]})
    )
    client = create_client("test-key", base_url=BASE_URL, transport=transport)
    try:
        answer = ask_question(
            client,
            model="m",
            document_text="d",
            history=[],
            question="q",
        )
    finally:
        client.close()
    assert answer == "ok"
    assert client.headers["authorization"] == "Bearer test-key"


def test_ask_question_parses_empty_content_as_error() -> None:
    client = _client(httpx.Response(200, json={"choices": [{"message": {"content": "   "}}]}))

    with pytest.raises(OpenRouterServiceError):
        ask_question(client, model="m", document_text="d", history=[], question="q")


def test_ask_question_handles_missing_choices() -> None:
    client = _client(httpx.Response(200, json={"id": "x"}))

    with pytest.raises(OpenRouterServiceError):
        ask_question(client, model="m", document_text="d", history=[], question="q")


def test_ask_question_handles_invalid_json() -> None:
    client = _client(httpx.Response(200, text="not json"))

    with pytest.raises(OpenRouterServiceError):
        ask_question(client, model="m", document_text="d", history=[], question="q")


def test_ask_question_maps_authentication_error() -> None:
    client = _client(httpx.Response(401, json={"error": {"message": "bad"}}))

    with pytest.raises(OpenRouterServiceError) as excinfo:
        ask_question(client, model="m", document_text="d", history=[], question="q")
    assert "OPENROUTER_API_KEY" in excinfo.value.message


def test_ask_question_maps_rate_limit_error() -> None:
    client = _client(httpx.Response(429, json={}))

    with pytest.raises(OpenRouterServiceError) as excinfo:
        ask_question(client, model="m", document_text="d", history=[], question="q")
    assert "rate limit" in excinfo.value.message


def test_ask_question_maps_server_error() -> None:
    client = _client(httpx.Response(500, json={}))

    with pytest.raises(OpenRouterServiceError) as excinfo:
        ask_question(client, model="m", document_text="d", history=[], question="q")
    assert "OpenRouter" in excinfo.value.message


def test_ask_question_maps_network_failure() -> None:
    client = _client(
        httpx.Response(200),
        transport_error=httpx.ConnectError("boom"),
    )

    with pytest.raises(OpenRouterServiceError) as excinfo:
        ask_question(client, model="m", document_text="d", history=[], question="q")
    assert "شبکه" in excinfo.value.message
