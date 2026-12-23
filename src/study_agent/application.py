"""Typed application service for grounded study questions and conversation state.

This layer owns request validation and bounded conversation bookkeeping while
delegating retrieval and generation to :class:`AnsweringService`. Providers,
the validated index, and the conversation store are injected explicitly.
"""

from __future__ import annotations

from typing import Literal, Self

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StrictInt,
    StrictStr,
    field_validator,
    model_validator,
)

from study_agent.answering.config import GenerationConfig
from study_agent.answering.errors import (
    AnsweringConfigurationError,
    AnsweringValidationError,
)
from study_agent.answering.models import AnswerStatus, Citation
from study_agent.answering.service import AnsweringService
from study_agent.chat.provider import ChatProvider
from study_agent.conversation.config import ConversationConfig
from study_agent.conversation.models import (
    ConversationMessage,
    ConversationRole,
)
from study_agent.conversation.store import ConversationStore, InMemoryConversationStore
from study_agent.conversation.validation import validate_conversation_id
from study_agent.embeddings.loader import LoadedEmbeddingIndex
from study_agent.embeddings.provider import EmbeddingProvider
from study_agent.retrieval.config import RetrievalConfig


class QuestionRequest(BaseModel):
    """One validated student question and optional conversation continuation."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    question: StrictStr = Field(min_length=1)
    conversation_id: StrictStr | None = None

    @field_validator("question")
    @classmethod
    def _validate_question(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("question must not be empty or whitespace-only")
        return value

    @field_validator("conversation_id")
    @classmethod
    def _validate_conversation_id(cls, value: str | None) -> str | None:
        if value is None:
            return None
        if not value.strip():
            raise ValueError("conversation_id must not be empty or whitespace-only")
        return value


class AnswerResponse(BaseModel):
    """Structured answer, validated citations, and conversation identifier."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    status: AnswerStatus
    answer: StrictStr = Field(min_length=1)
    citations: tuple[Citation, ...] = ()
    conversation_id: StrictStr = Field(min_length=1)
    excluded_evidence_count: StrictInt = Field(default=0, ge=0)

    @model_validator(mode="after")
    def _validate_citation_presence(self) -> Self:
        if self.status is AnswerStatus.ANSWERED and not self.citations:
            raise ValueError("answered responses must include validated citations")
        if self.status is not AnswerStatus.ANSWERED and self.citations:
            raise ValueError("abstention responses must not include citations")
        return self


class HealthStatus(BaseModel):
    """Lightweight readiness summary for the loaded validated index."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    status: Literal["ok"] = "ok"
    index_chunks: StrictInt = Field(ge=1)
    index_records: StrictInt = Field(ge=1)


class StudyAgentApplication:
    """Application façade with injectable index, providers, and conversation store."""

    def __init__(
        self,
        *,
        index: LoadedEmbeddingIndex,
        embedding_provider: EmbeddingProvider,
        chat_provider: ChatProvider,
        conversation_store: ConversationStore | None = None,
        generation_config: GenerationConfig | None = None,
        retrieval_config: RetrievalConfig | None = None,
    ) -> None:
        if generation_config is not None and not isinstance(
            generation_config,
            GenerationConfig,
        ):
            raise AnsweringConfigurationError(
                "generation config must be a GenerationConfig",
            )
        resolved_generation = (
            generation_config if generation_config is not None else GenerationConfig()
        )
        self._service = AnsweringService(
            index=index,
            embedding_provider=embedding_provider,
            chat_provider=chat_provider,
            generation_config=resolved_generation,
            retrieval_config=retrieval_config,
        )
        self._index = index
        store = (
            conversation_store if conversation_store is not None else InMemoryConversationStore()
        )
        if not callable(getattr(store, "create", None)) or not callable(
            getattr(store, "append_messages", None),
        ):
            raise AnsweringConfigurationError(
                "conversation store must provide create and append_messages methods",
            )
        store_config = getattr(store, "config", None)
        if isinstance(store_config, ConversationConfig) and (
            resolved_generation.max_question_chars > store_config.max_chars
        ):
            raise AnsweringConfigurationError(
                "max_question_chars must not exceed conversation store max_chars",
            )
        self._store = store
        self._generation_config = resolved_generation

    @property
    def generation_config(self) -> GenerationConfig:
        """Return the immutable generation bounds used by this application."""

        return self._generation_config

    def health(self) -> HealthStatus:
        """Return readiness information without provider or network access."""

        return HealthStatus(
            index_chunks=self._index.chunk_count,
            index_records=self._index.record_count,
        )

    def ask(self, request: QuestionRequest) -> AnswerResponse:
        """Answer one question and persist a bounded conversation turn in memory."""

        if not isinstance(request, QuestionRequest):
            raise AnsweringValidationError("request must be a QuestionRequest")

        if request.conversation_id is None:
            history: tuple[ConversationMessage, ...] = ()
        else:
            conversation_id = validate_conversation_id(request.conversation_id)
            history = self._store.get(conversation_id).messages

        result = self._service.answer(request.question, history=history)

        user_message = ConversationMessage(
            role=ConversationRole.USER,
            content=request.question,
        )
        assistant_message = ConversationMessage(
            role=ConversationRole.ASSISTANT,
            content=result.answer,
        )
        if request.conversation_id is None:
            conversation = self._store.create((user_message, assistant_message))
        else:
            conversation = self._store.append_messages(
                request.conversation_id,
                (user_message, assistant_message),
            )

        return AnswerResponse(
            status=result.status,
            answer=result.answer,
            citations=result.citations,
            conversation_id=conversation.conversation_id,
            excluded_evidence_count=result.excluded_evidence_count,
        )


__all__ = [
    "AnswerResponse",
    "HealthStatus",
    "QuestionRequest",
    "StudyAgentApplication",
]
