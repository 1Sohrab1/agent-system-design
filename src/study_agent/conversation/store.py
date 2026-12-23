"""Process-local, injectable in-memory conversation storage.

Conversations are intentionally not persisted: they exist only for the lifetime
of the store instance and are lost on restart. No user accounts, authentication,
database, or secret storage are involved. Appending keeps a deterministic
suffix of the most recent messages within the configured count and character
bounds without truncating message text.
"""

from __future__ import annotations

import threading
import uuid
from collections.abc import Callable, Sequence
from typing import Protocol

from study_agent.conversation.config import ConversationConfig
from study_agent.conversation.errors import (
    ConversationConfigurationError,
    ConversationNotFoundError,
    ConversationValidationError,
)
from study_agent.conversation.models import Conversation, ConversationMessage
from study_agent.conversation.validation import (
    validate_conversation_id,
    validate_conversation_messages,
)


class ConversationStore(Protocol):
    """Injectable conversation storage contract."""

    def create(
        self,
        messages: Sequence[ConversationMessage] = (),
    ) -> Conversation: ...

    def get(self, conversation_id: str) -> Conversation: ...

    def append_messages(
        self,
        conversation_id: str,
        messages: Sequence[ConversationMessage],
    ) -> Conversation: ...


def _default_id_factory() -> str:
    return uuid.uuid4().hex


class InMemoryConversationStore:
    """Thread-safe in-memory conversation store with bounded history."""

    def __init__(
        self,
        config: ConversationConfig | None = None,
        *,
        id_factory: Callable[[], str] | None = None,
    ) -> None:
        if config is not None and not isinstance(config, ConversationConfig):
            raise ConversationConfigurationError("config must be a ConversationConfig")
        if id_factory is not None and not callable(id_factory):
            raise ConversationConfigurationError("id_factory must be callable")

        self._config = config if config is not None else ConversationConfig()
        self._id_factory = id_factory if id_factory is not None else _default_id_factory
        self._conversations: dict[str, Conversation] = {}
        self._lock = threading.Lock()

    @property
    def config(self) -> ConversationConfig:
        """Return the immutable storage bounds."""

        return self._config

    def create(
        self,
        messages: Sequence[ConversationMessage] = (),
    ) -> Conversation:
        """Create a conversation with a stable generated identifier."""

        validated = self._validate_bounded_messages(messages)

        with self._lock:
            conversation_id = validate_conversation_id(self._id_factory())
            if conversation_id in self._conversations:
                raise ConversationValidationError(
                    "generated conversation ID already exists in the store",
                )
            conversation = Conversation(
                conversation_id=conversation_id,
                messages=self._trim(validated),
            )
            self._conversations[conversation_id] = conversation
            return conversation

    def get(self, conversation_id: str) -> Conversation:
        """Return the current snapshot for one conversation identifier."""

        validated_id = validate_conversation_id(conversation_id)
        with self._lock:
            conversation = self._conversations.get(validated_id)
            if conversation is None:
                raise ConversationNotFoundError()
            return conversation

    def append_messages(
        self,
        conversation_id: str,
        messages: Sequence[ConversationMessage],
    ) -> Conversation:
        """Atomically append messages and keep a deterministic recent suffix."""

        validated_id = validate_conversation_id(conversation_id)
        validated = self._validate_bounded_messages(messages)
        if not validated:
            return self.get(validated_id)

        with self._lock:
            existing = self._conversations.get(validated_id)
            if existing is None:
                raise ConversationNotFoundError()
            combined = existing.messages + validated
            updated = Conversation(
                conversation_id=validated_id,
                messages=self._trim(combined),
            )
            self._conversations[validated_id] = updated
            return updated

    def _validate_bounded_messages(
        self,
        messages: object,
    ) -> tuple[ConversationMessage, ...]:
        validated = validate_conversation_messages(messages)
        for index, message in enumerate(validated):
            if len(message.content) > self._config.max_chars:
                raise ConversationValidationError(
                    f"message at index {index} exceeds conversation max_chars "
                    f"({self._config.max_chars})",
                )
        return validated

    def _trim(
        self,
        messages: tuple[ConversationMessage, ...],
    ) -> tuple[ConversationMessage, ...]:
        if self._config.max_messages == 0:
            return ()

        kept_reversed: list[ConversationMessage] = []
        used_chars = 0
        for message in reversed(messages):
            if len(kept_reversed) >= self._config.max_messages:
                break
            next_chars = used_chars + len(message.content)
            if next_chars > self._config.max_chars:
                break
            kept_reversed.append(message)
            used_chars = next_chars
        return tuple(reversed(kept_reversed))
