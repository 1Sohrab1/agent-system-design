from __future__ import annotations

import pytest
from pydantic import ValidationError

from study_agent.conversation import (
    ConversationConfig,
    ConversationConfigurationError,
    ConversationMessage,
    ConversationNotFoundError,
    ConversationRole,
    ConversationValidationError,
    InMemoryConversationStore,
    validate_conversation_id,
    validate_conversation_messages,
)


def _message(role: ConversationRole, content: str) -> ConversationMessage:
    return ConversationMessage(role=role, content=content)


def test_new_conversation_has_stable_id_and_can_be_continued() -> None:
    store = InMemoryConversationStore(id_factory=lambda: "conv-1")

    created = store.create((_message(ConversationRole.USER, "first question"),))
    assert created.conversation_id == "conv-1"
    assert created.messages == (_message(ConversationRole.USER, "first question"),)

    updated = store.append_messages(
        "conv-1",
        (
            _message(ConversationRole.ASSISTANT, "first answer"),
            _message(ConversationRole.USER, "second question"),
        ),
    )

    assert updated.conversation_id == "conv-1"
    assert [message.content for message in updated.messages] == [
        "first question",
        "first answer",
        "second question",
    ]
    assert store.get("conv-1") == updated
    assert store.get("conv-1").total_chars == sum(
        len(message.content) for message in updated.messages
    )


def test_missing_conversation_and_invalid_ids_raise_typed_errors() -> None:
    store = InMemoryConversationStore(id_factory=lambda: "conv-1")

    with pytest.raises(ConversationNotFoundError):
        store.get("missing")

    for invalid_id in ["", " has-space", "a/b", "x" * 129, 123, None]:
        with pytest.raises(ConversationValidationError):
            validate_conversation_id(invalid_id)


def test_conversation_roles_allow_only_user_and_assistant() -> None:
    with pytest.raises(ValidationError):
        ConversationMessage(role="system", content="client system instructions")  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        ConversationMessage(role="tool", content="tool input")  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        ConversationMessage(role=ConversationRole.USER, content="   ")
    with pytest.raises(ValidationError):
        ConversationMessage(role=ConversationRole.USER, content="")
    with pytest.raises(ValidationError):
        ConversationMessage(
            role=ConversationRole.USER,
            content="ok",
            extra="forbidden",  # type: ignore[call-arg]
        )
    with pytest.raises(ValidationError):
        ConversationMessage(role=ConversationRole.USER, content=123)  # type: ignore[arg-type]


def test_history_validation_rejects_invalid_shapes_and_messages() -> None:
    valid = _message(ConversationRole.USER, "question")
    for invalid in [
        "not a sequence",
        {"role": "user", "content": "x"},
        [{"role": "user", "content": "x"}],
        [valid, {"role": "assistant", "content": "x"}],
    ]:
        with pytest.raises(ConversationValidationError):
            validate_conversation_messages(invalid)


def test_bounded_history_keeps_deterministic_recent_suffix_by_message_count() -> None:
    store = InMemoryConversationStore(
        ConversationConfig(max_messages=3, max_chars=1000),
        id_factory=lambda: "conv-1",
    )
    conversation = store.create(
        tuple(_message(ConversationRole.USER, f"m{index}") for index in range(5)),
    )

    assert [message.content for message in conversation.messages] == ["m2", "m3", "m4"]

    updated = store.append_messages("conv-1", (_message(ConversationRole.USER, "m5"),))
    assert [message.content for message in updated.messages] == ["m3", "m4", "m5"]


def test_bounded_history_keeps_deterministic_recent_suffix_by_chars() -> None:
    store = InMemoryConversationStore(
        ConversationConfig(max_messages=10, max_chars=10),
        id_factory=lambda: "conv-1",
    )
    conversation = store.create(
        (
            _message(ConversationRole.USER, "1234"),
            _message(ConversationRole.ASSISTANT, "5678"),
            _message(ConversationRole.USER, "90"),
            _message(ConversationRole.ASSISTANT, "abc"),
        ),
    )

    assert [message.content for message in conversation.messages] == ["5678", "90", "abc"]


def test_zero_message_limit_keeps_empty_history() -> None:
    store = InMemoryConversationStore(
        ConversationConfig(max_messages=0, max_chars=10),
        id_factory=lambda: "conv-1",
    )

    created = store.create((_message(ConversationRole.USER, "question"),))
    assert created.messages == ()


def test_single_message_longer_than_max_chars_is_rejected_not_truncated() -> None:
    store = InMemoryConversationStore(
        ConversationConfig(max_messages=10, max_chars=5),
        id_factory=lambda: "conv-1",
    )

    with pytest.raises(ConversationValidationError, match="exceeds conversation max_chars"):
        store.create((_message(ConversationRole.USER, "123456"),))


def test_create_validates_id_factory_and_duplicate_ids() -> None:
    with pytest.raises(ConversationConfigurationError):
        InMemoryConversationStore(config="bad")  # type: ignore[arg-type]
    with pytest.raises(ConversationConfigurationError):
        InMemoryConversationStore(id_factory="bad")  # type: ignore[arg-type]

    store = InMemoryConversationStore(id_factory=lambda: "same")
    store.create()
    with pytest.raises(ConversationValidationError, match="already exists"):
        store.create()

    invalid_store = InMemoryConversationStore(id_factory=lambda: "bad/id")
    with pytest.raises(ConversationValidationError):
        invalid_store.create()


def test_conversation_config_bounds() -> None:
    with pytest.raises(ValidationError):
        ConversationConfig(max_messages=-1)
    with pytest.raises(ValidationError):
        ConversationConfig(max_chars=0)
    with pytest.raises(ValidationError):
        ConversationConfig(extra_field=True)  # type: ignore[call-arg]


def test_store_is_process_local_and_independent_instances() -> None:
    first = InMemoryConversationStore(id_factory=lambda: "conv-1")
    second = InMemoryConversationStore(id_factory=lambda: "conv-1")
    first.create()

    assert first.get("conv-1").conversation_id == "conv-1"
    with pytest.raises(ConversationNotFoundError):
        second.get("conv-1")
