"""API error translation tests."""

import httpx
import pytest
from google.genai import errors as genai_errors

from assistant.errors import translate_api_error


def _api_error(code: int) -> genai_errors.APIError:
    payload = {"error": {"message": "boom", "status": "SOME_STATUS"}}
    return genai_errors.APIError(code, payload)


@pytest.mark.parametrize(
    ("code", "fragment"),
    [
        (400, "GEMINI_API_KEY"),
        (401, "GEMINI_API_KEY"),
        (404, "GEMINI_MODEL"),
        (429, "rate limit"),
        (503, "در دسترس نیست"),
    ],
)
def test_api_error_codes_map_to_persian_messages(code: int, fragment: str) -> None:
    message = translate_api_error(_api_error(code))

    assert fragment in message


def test_unknown_code_includes_status_code() -> None:
    message = translate_api_error(_api_error(418))

    assert "418" in message


def test_timeout_maps_to_persian_message() -> None:
    error = httpx.TimeoutException("timed out")

    assert "زمان انتظار" in translate_api_error(error)


def test_connect_error_maps_to_persian_message() -> None:
    error = httpx.ConnectError("refused")

    assert "ارتباط" in translate_api_error(error)
