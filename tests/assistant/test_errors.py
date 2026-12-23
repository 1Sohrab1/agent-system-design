"""API error translation tests."""

import httpx
import pytest

from assistant.errors import translate_api_error


def _http_error(status: int) -> httpx.HTTPStatusError:
    request = httpx.Request("POST", "https://openrouter.ai/api/v1/chat/completions")
    response = httpx.Response(status, request=request)
    return httpx.HTTPStatusError("error", request=request, response=response)


@pytest.mark.parametrize(
    ("status", "fragment"),
    [
        (400, "OPENROUTER_API_KEY"),
        (401, "OPENROUTER_API_KEY"),
        (404, "OPENROUTER_MODEL"),
        (429, "rate limit"),
        (503, "در دسترس نیست"),
    ],
)
def test_http_error_codes_map_to_persian_messages(status: int, fragment: str) -> None:
    message = translate_api_error(_http_error(status))

    assert fragment in message


def test_unknown_status_includes_status_code() -> None:
    message = translate_api_error(_http_error(418))

    assert "418" in message


def test_timeout_maps_to_persian_message() -> None:
    error = httpx.TimeoutException("timed out")

    assert "زمان انتظار" in translate_api_error(error)


def test_connect_error_maps_to_persian_message() -> None:
    error = httpx.ConnectError("refused")

    assert "ارتباط" in translate_api_error(error)
