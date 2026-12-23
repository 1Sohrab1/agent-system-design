"""Conversation history and request assembly tests."""

from google.genai import types

from assistant.gemini import (
    MAX_HISTORY_MESSAGES,
    ChatMessage,
    build_contents,
    trim_history,
)


def _messages(count: int) -> list[ChatMessage]:
    """Build alternating user/assistant messages, starting with a user turn."""
    return [
        ChatMessage(role="user" if index % 2 == 0 else "assistant", text=f"m{index}")
        for index in range(count)
    ]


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


def test_build_contents_includes_file_history_and_question() -> None:
    history = _messages(4)

    contents = build_contents("files/abc", "application/pdf", history, "سؤال من")

    assert len(contents) == 6  # document + 4 history turns + question
    assert contents[0].role == "user"
    first_parts = contents[0].parts
    assert first_parts is not None
    file_data = first_parts[0].file_data
    assert file_data is not None
    assert file_data.file_uri == "files/abc"
    assert file_data.mime_type == "application/pdf"
    assert [content.role for content in contents[1:-1]] == ["user", "model", "user", "model"]
    last_parts = contents[-1].parts
    assert last_parts is not None
    assert last_parts[0].text == "سؤال من"


def test_build_contents_bounds_history() -> None:
    contents = build_contents("files/abc", "application/pdf", _messages(50), "q")

    assert len(contents) <= 1 + MAX_HISTORY_MESSAGES + 1


def test_build_contents_without_history() -> None:
    contents = build_contents("files/abc", "application/pdf", [], "q")

    assert len(contents) == 2
    assert all(isinstance(content.parts, list) for content in contents)
    middle_parts = contents[1].parts
    assert middle_parts is not None
    assert middle_parts[0].text == "q"


def test_from_uri_sets_expected_part_type() -> None:
    part = types.Part.from_uri(file_uri="files/abc", mime_type="application/pdf")

    assert part.file_data is not None
    assert part.text is None
