from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from study_agent.answering import (
    AnsweringConfigurationError,
    AnsweringValidationError,
    AnswerStatus,
    CitationValidationError,
    GenerationConfig,
)
from study_agent.application import (
    AnswerResponse,
    HealthStatus,
    QuestionRequest,
    StudyAgentApplication,
)
from study_agent.chat import ChatProviderError
from study_agent.conversation import (
    ConversationConfig,
    ConversationNotFoundError,
    ConversationValidationError,
    InMemoryConversationStore,
)
from study_agent.embeddings import load_embedding_index
from study_agent.retrieval import RetrievalConfig
from support import (
    FakeChatProvider,
    FakeEmbeddingProvider,
    chat_response,
    embedding_batch,
    make_chunk,
    make_index,
)


def _app(
    tmp_path: Path,
    *,
    chat_responses: list[object] | None = None,
    embedding_responses: list[object] | None = None,
    store: InMemoryConversationStore | None = None,
    generation_config: GenerationConfig | None = None,
    retrieval_config: RetrievalConfig | None = None,
):
    chunk = make_chunk(
        "A flip-flop stores one bit of state.",
        index=0,
        page_start=12,
        page_end=13,
        heading_path=("Chapter 2", "Flip-Flops"),
    )
    fixture = make_index(tmp_path, (chunk,), ((1.0, 0.0),))
    index = load_embedding_index(fixture.index_path, fixture.chunks_path)
    embedding = FakeEmbeddingProvider(
        responses=embedding_responses
        if embedding_responses is not None
        else [embedding_batch((1.0, 0.0))],
    )
    chat = FakeChatProvider(
        responses=chat_responses
        if chat_responses is not None
        else [chat_response("پاسخ فارسی [E1]")],
    )
    conversation_store = (
        store if store is not None else InMemoryConversationStore(id_factory=lambda: "conv-1")
    )
    application = StudyAgentApplication(
        index=index,
        embedding_provider=embedding,
        chat_provider=chat,
        conversation_store=conversation_store,
        generation_config=generation_config,
        retrieval_config=retrieval_config,
    )
    return application, embedding, chat, conversation_store, chunk


def test_health_reports_validated_index_counts_without_provider_calls(tmp_path: Path) -> None:
    application, embedding, chat, _, _ = _app(tmp_path)

    health = application.health()

    assert health == HealthStatus(status="ok", index_chunks=1, index_records=1)
    assert embedding.calls == []
    assert chat.calls == []


def test_valid_request_returns_structured_response_and_records_conversation(
    tmp_path: Path,
) -> None:
    application, embedding, chat, store, chunk = _app(tmp_path)

    response = application.ask(QuestionRequest(question="فلیپ‌فلاپ چیست؟"))

    assert isinstance(response, AnswerResponse)
    assert response.status is AnswerStatus.ANSWERED
    assert response.answer == "پاسخ فارسی [E1]"
    assert response.conversation_id == "conv-1"
    assert response.excluded_evidence_count == 0
    assert len(response.citations) == 1
    citation = response.citations[0]
    assert citation.evidence_id == "E1"
    assert citation.chunk_id == chunk.chunk_id
    assert citation.source_filename == "book.pdf"
    assert citation.page_start == 12
    assert citation.page_end == 13
    assert citation.page_range == "12-13"
    assert embedding.calls == [("فلیپ‌فلاپ چیست؟",)]
    assert len(chat.calls) == 1
    conversation = store.get("conv-1")
    assert [message.content for message in conversation.messages] == [
        "فلیپ‌فلاپ چیست؟",
        "پاسخ فارسی [E1]",
    ]


def test_continuation_uses_stored_history_and_is_bounded(tmp_path: Path) -> None:
    ids = iter(["conv-1", "conv-2"])
    store = InMemoryConversationStore(
        ConversationConfig(max_messages=3, max_chars=2000),
        id_factory=lambda: next(ids),
    )
    application, embedding, chat, store, _ = _app(
        tmp_path,
        chat_responses=[
            chat_response("پاسخ اول [E1]"),
            chat_response("پاسخ دوم [E1]"),
        ],
        embedding_responses=[
            embedding_batch((1.0, 0.0)),
            embedding_batch((1.0, 0.0)),
        ],
        store=store,
    )

    first = application.ask(QuestionRequest(question="پرسش اول"))
    second = application.ask(
        QuestionRequest(
            question="پرسش دوم",
            conversation_id=first.conversation_id,
        ),
    )

    assert first.conversation_id == "conv-1"
    assert second.conversation_id == "conv-1"
    assert embedding.calls == [("پرسش اول",), ("پرسش دوم",)]
    second_messages = chat.calls[1]
    assert [message.content for message in second_messages[1:-1]] == [
        "پرسش اول",
        "پاسخ اول [E1]",
    ]
    assert [message.content for message in store.get("conv-1").messages] == [
        "پاسخ اول [E1]",
        "پرسش دوم",
        "پاسخ دوم [E1]",
    ]


def test_insufficient_evidence_abstains_records_response_and_skips_chat(tmp_path: Path) -> None:
    application, embedding, chat, store, _ = _app(
        tmp_path,
        embedding_responses=[embedding_batch((0.0, 0.0))],
    )

    response = application.ask(QuestionRequest(question="question"))

    assert response.status is AnswerStatus.INSUFFICIENT_EVIDENCE
    assert response.citations == ()
    assert response.answer
    assert len(embedding.calls) == 1
    assert chat.calls == []
    assert len(store.get(response.conversation_id).messages) == 2


def test_invalid_requests_and_history_fail_before_provider_calls(tmp_path: Path) -> None:
    application, embedding, chat, _, _ = _app(tmp_path)

    with pytest.raises(ValidationError):
        QuestionRequest(question="   ")
    with pytest.raises(ValidationError):
        QuestionRequest(question="q", system="client system prompt")  # type: ignore[call-arg]
    with pytest.raises(ValidationError):
        QuestionRequest(question="q", conversation_id="   ")
    with pytest.raises(AnsweringValidationError):
        application.ask("not a request")  # type: ignore[arg-type]
    with pytest.raises(AnsweringValidationError, match="max_question_chars"):
        _app(
            tmp_path / "limit",
            generation_config=GenerationConfig(max_question_chars=3),
        )[0].ask(QuestionRequest(question="1234"))
    with pytest.raises(ConversationValidationError):
        application.ask(
            QuestionRequest(question="question", conversation_id="bad/id"),
        )
    with pytest.raises(ConversationNotFoundError):
        application.ask(
            QuestionRequest(question="question", conversation_id="missing"),
        )

    assert embedding.calls == []
    assert chat.calls == []


def test_provider_failure_does_not_mutate_or_create_conversation(tmp_path: Path) -> None:
    store = InMemoryConversationStore(id_factory=lambda: "conv-1")
    application, _, chat, store, _ = _app(
        tmp_path,
        chat_responses=[ChatProviderError("synthetic failure", status_code=503)],
        store=store,
    )

    with pytest.raises(ChatProviderError):
        application.ask(QuestionRequest(question="question"))

    assert len(chat.calls) == 1
    with pytest.raises(ConversationNotFoundError):
        store.get("conv-1")


def test_chat_failure_on_existing_conversation_preserves_history(tmp_path: Path) -> None:
    store = InMemoryConversationStore(id_factory=lambda: "conv-1")
    existing = store.create()
    application, _, _, store, _ = _app(
        tmp_path,
        chat_responses=[ChatProviderError("synthetic failure", status_code=503)],
        store=store,
    )

    with pytest.raises(ChatProviderError):
        application.ask(
            QuestionRequest(
                question="question",
                conversation_id=existing.conversation_id,
            ),
        )

    assert store.get(existing.conversation_id) == existing


def test_invalid_citations_are_rejected_without_storing_turn(tmp_path: Path) -> None:
    application, _, _, store, _ = _app(
        tmp_path,
        chat_responses=[chat_response("پاسخ بدون ارجاع")],
    )

    with pytest.raises(CitationValidationError):
        application.ask(QuestionRequest(question="question"))

    with pytest.raises(ConversationNotFoundError):
        store.get("conv-1")


def test_application_configuration_and_store_compatibility(tmp_path: Path) -> None:
    chunk = make_chunk("Evidence text.", index=0)
    fixture = make_index(tmp_path, (chunk,), ((1.0, 0.0),))
    index = load_embedding_index(fixture.index_path, fixture.chunks_path)
    embedding = FakeEmbeddingProvider(responses=[embedding_batch((1.0, 0.0))])
    chat = FakeChatProvider(responses=[chat_response()])

    with pytest.raises(AnsweringConfigurationError, match="GenerationConfig"):
        StudyAgentApplication(
            index=index,
            embedding_provider=embedding,
            chat_provider=chat,
            generation_config="bad",  # type: ignore[arg-type]
        )
    with pytest.raises(AnsweringConfigurationError, match="conversation store"):
        StudyAgentApplication(
            index=index,
            embedding_provider=embedding,
            chat_provider=chat,
            conversation_store="bad",  # type: ignore[arg-type]
        )
    with pytest.raises(AnsweringConfigurationError, match="max_question_chars"):
        StudyAgentApplication(
            index=index,
            embedding_provider=embedding,
            chat_provider=chat,
            conversation_store=InMemoryConversationStore(
                ConversationConfig(max_chars=5),
            ),
            generation_config=GenerationConfig(max_question_chars=6),
        )
    assert embedding.calls == []
    assert chat.calls == []
