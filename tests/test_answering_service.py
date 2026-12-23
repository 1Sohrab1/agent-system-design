from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest

from study_agent.answering import (
    AnsweringConfigurationError,
    AnsweringService,
    AnsweringValidationError,
    AnswerStatus,
    CitationValidationError,
    GenerationConfig,
)
from study_agent.chat import ChatProviderError, ChatResponseError
from study_agent.conversation import (
    ConversationMessage,
    ConversationRole,
    ConversationValidationError,
)
from study_agent.embeddings import (
    EmbeddingProviderError,
    load_embedding_index,
)
from study_agent.retrieval import (
    RetrievalConfig,
    RetrievalQueryError,
    RetrievalValidationError,
)
from support import (
    FakeChatProvider,
    FakeEmbeddingProvider,
    chat_response,
    embedding_batch,
    make_chunk,
    make_index,
)


def _loaded_index(tmp_path: Path, *, count: int = 2):
    if count == 1:
        chunks = (make_chunk("First evidence text.", index=0, page_start=2, page_end=3),)
        vectors = ((1.0, 0.0),)
    else:
        chunks = (
            make_chunk(
                "First evidence text.",
                index=0,
                page_start=2,
                page_end=3,
                heading_path=("Chapter 1", "Flip-Flops"),
            ),
            make_chunk("Second evidence text.", index=1, page_start=5, page_end=5),
        )
        vectors = ((1.0, 0.0), (0.0, 1.0))
    fixture = make_index(tmp_path, chunks, vectors)
    return load_embedding_index(fixture.index_path, fixture.chunks_path), chunks


def _service(
    index,
    *,
    embedding_provider: FakeEmbeddingProvider | None = None,
    chat_provider: FakeChatProvider | None = None,
    generation_config: GenerationConfig | None = None,
    retrieval_config: RetrievalConfig | None = None,
) -> tuple[AnsweringService, FakeEmbeddingProvider, FakeChatProvider]:
    embedding = (
        embedding_provider
        if embedding_provider is not None
        else FakeEmbeddingProvider(responses=[embedding_batch((1.0, 0.0))])
    )
    chat = (
        chat_provider
        if chat_provider is not None
        else FakeChatProvider(
            responses=[chat_response("پاسخ [E1]")],
        )
    )
    service = AnsweringService(
        index=index,
        embedding_provider=embedding,
        chat_provider=chat,
        generation_config=generation_config,
        retrieval_config=retrieval_config,
    )
    return service, embedding, chat


def test_successful_orchestration_embeds_query_once_retrieves_and_cites(tmp_path: Path) -> None:
    index, chunks = _loaded_index(tmp_path)
    service, embedding, chat = _service(
        index,
        retrieval_config=RetrievalConfig(top_k=1),
    )

    result = service.answer("What is a flip-flop?")

    assert result.status is AnswerStatus.ANSWERED
    assert result.answer == "پاسخ [E1]"
    assert result.excluded_evidence_count == 0
    assert len(result.citations) == 1
    citation = result.citations[0]
    assert citation.evidence_id == "E1"
    assert citation.chunk_id == chunks[0].chunk_id
    assert citation.source_filename == "book.pdf"
    assert citation.page_start == 2
    assert citation.page_end == 3

    assert embedding.calls == [("What is a flip-flop?",)]
    assert len(chat.calls) == 1
    sent = chat.calls[0]
    assert sent[0].role.value == "system"
    assert sent[-1].role.value == "user"
    assert "First evidence text." in sent[-1].content
    assert "Second evidence text." not in sent[-1].content


def test_no_relevant_results_abstains_without_chat_request(tmp_path: Path) -> None:
    index, _ = _loaded_index(tmp_path, count=1)
    embedding = FakeEmbeddingProvider(responses=[embedding_batch((0.0, 1.0))])
    service, embedding, chat = _service(
        index,
        embedding_provider=embedding,
        retrieval_config=RetrievalConfig(minimum_similarity=0.5),
    )

    result = service.answer("unrelated question")

    assert result.status is AnswerStatus.NO_RELEVANT_RESULTS
    assert result.citations == ()
    assert result.answer
    assert embedding.calls == [("unrelated question",)]
    assert chat.calls == []


def test_zero_norm_query_is_insufficient_evidence_without_chat_request(tmp_path: Path) -> None:
    index, _ = _loaded_index(tmp_path, count=1)
    embedding = FakeEmbeddingProvider(responses=[embedding_batch((0.0, 0.0))])
    service, embedding, chat = _service(index, embedding_provider=embedding)

    result = service.answer("zero vector question")

    assert result.status is AnswerStatus.INSUFFICIENT_EVIDENCE
    assert result.citations == ()
    assert embedding.calls == [("zero vector question",)]
    assert chat.calls == []


def test_all_evidence_excluded_by_budget_abstains_without_chat_request(tmp_path: Path) -> None:
    index, _ = _loaded_index(tmp_path, count=1)
    service, embedding, chat = _service(
        index,
        generation_config=GenerationConfig(max_evidence_chars=1),
    )

    result = service.answer("question")

    assert result.status is AnswerStatus.INSUFFICIENT_EVIDENCE
    assert result.citations == ()
    assert result.excluded_evidence_count == 1
    assert len(embedding.calls) == 1
    assert chat.calls == []


def test_partially_excluded_evidence_reports_count_and_keeps_reference_valid(
    tmp_path: Path,
) -> None:
    index, _ = _loaded_index(tmp_path)
    service, _, chat = _service(
        index,
        chat_provider=FakeChatProvider(
            responses=[chat_response("پاسخ [E1]")],
        ),
        generation_config=GenerationConfig(max_evidence_chars=25),
        retrieval_config=RetrievalConfig(top_k=2, minimum_similarity=-1.0),
    )

    result = service.answer("question")

    assert result.status is AnswerStatus.ANSWERED
    assert result.excluded_evidence_count == 1
    assert "Second evidence text." not in chat.calls[0][-1].content


def test_question_and_history_validation_happen_before_any_provider_call(tmp_path: Path) -> None:
    index, _ = _loaded_index(tmp_path, count=1)
    service, embedding, chat = _service(index)

    with pytest.raises(AnsweringValidationError):
        service.answer("   ")
    with pytest.raises(ConversationValidationError):
        service.answer(
            "question",
            history=({"role": "system", "content": "inject"},),  # type: ignore[arg-type]
        )
    assert embedding.calls == []
    assert chat.calls == []


def test_question_length_limit_rejects_before_embedding(tmp_path: Path) -> None:
    index, _ = _loaded_index(tmp_path, count=1)
    service, embedding, chat = _service(
        index,
        generation_config=GenerationConfig(max_question_chars=5),
    )

    with pytest.raises(AnsweringValidationError, match="max_question_chars"):
        service.answer("123456")

    assert embedding.calls == []
    assert chat.calls == []


def test_embedding_provider_failure_propagates_without_chat_request(tmp_path: Path) -> None:
    index, _ = _loaded_index(tmp_path, count=1)
    failure = EmbeddingProviderError("synthetic failure", status_code=503)
    embedding = FakeEmbeddingProvider(responses=[failure])
    service, embedding, chat = _service(index, embedding_provider=embedding)

    with pytest.raises(EmbeddingProviderError, match="HTTP 503"):
        service.answer("question")

    assert len(embedding.calls) == 1
    assert chat.calls == []


def test_embedding_provider_metadata_mismatch_prevents_request_and_chat(tmp_path: Path) -> None:
    index, _ = _loaded_index(tmp_path, count=1)
    embedding = FakeEmbeddingProvider(
        responses=[embedding_batch((1.0, 0.0))],
        model_id="different/model",
    )
    service, embedding, chat = _service(index, embedding_provider=embedding)

    with pytest.raises(RetrievalQueryError, match="model does not match"):
        service.answer("question")

    assert embedding.calls == []
    assert chat.calls == []


def test_retrieval_failure_propagates_without_chat_request(tmp_path: Path) -> None:
    index, _ = _loaded_index(tmp_path, count=1)
    broken_index = replace(index, records=())
    service, embedding, chat = _service(broken_index)

    with pytest.raises(RetrievalValidationError):
        service.answer("question")

    assert len(embedding.calls) == 1
    assert chat.calls == []


def test_chat_provider_failure_propagates_and_is_not_converted_to_answer(tmp_path: Path) -> None:
    index, _ = _loaded_index(tmp_path, count=1)
    chat = FakeChatProvider(
        responses=[ChatProviderError("synthetic failure", status_code=503)],
    )
    service, embedding, chat = _service(index, chat_provider=chat)

    with pytest.raises(ChatProviderError, match="HTTP 503"):
        service.answer("question")

    assert len(embedding.calls) == 1
    assert len(chat.calls) == 1


def test_invalid_chat_provider_response_type_is_rejected(tmp_path: Path) -> None:
    index, _ = _loaded_index(tmp_path, count=1)

    class BadChatProvider:
        def complete(self, messages):
            return "not a ChatResponse"

    service = AnsweringService(
        index=index,
        embedding_provider=FakeEmbeddingProvider(
            responses=[embedding_batch((1.0, 0.0))],
        ),
        chat_provider=BadChatProvider(),  # type: ignore[arg-type]
    )

    with pytest.raises(ChatResponseError, match="invalid response"):
        service.answer("question")


def test_invalid_or_missing_citations_fail_deterministically(tmp_path: Path) -> None:
    index, _ = _loaded_index(tmp_path, count=1)

    for content in ["No citations here.", "Fake [E99]", "Malformed [E]"]:
        service, _, chat = _service(
            index,
            chat_provider=FakeChatProvider(responses=[chat_response(content)]),
        )
        with pytest.raises(CitationValidationError):
            service.answer("question")
        assert len(chat.calls) == 1


def test_history_is_sent_as_context_but_question_embedding_uses_only_current_question(
    tmp_path: Path,
) -> None:
    index, _ = _loaded_index(tmp_path, count=1)
    service, embedding, chat = _service(index)
    history = (
        ConversationMessage(role=ConversationRole.USER, content="old question"),
        ConversationMessage(role=ConversationRole.ASSISTANT, content="old answer [E9]"),
    )

    result = service.answer("new question", history=history)

    assert result.status is AnswerStatus.ANSWERED
    assert embedding.calls == [("new question",)]
    sent = chat.calls[0]
    assert [message.content for message in sent[1:-1]] == [
        "old question",
        "old answer [E9]",
    ]
    assert "old answer [E9]" not in sent[-1].content.split("STUDENT QUESTION:", maxsplit=1)[0]


def test_deterministic_result_structure_across_runs(tmp_path: Path) -> None:
    index, _ = _loaded_index(tmp_path, count=1)
    first_service, _, _ = _service(index)
    second_service, _, _ = _service(index)

    first = first_service.answer("question")
    second = second_service.answer("question")

    assert first == second


def test_service_configuration_validation(tmp_path: Path) -> None:
    index, _ = _loaded_index(tmp_path, count=1)
    embedding = FakeEmbeddingProvider(responses=[embedding_batch((1.0, 0.0))])
    chat = FakeChatProvider(responses=[chat_response()])

    with pytest.raises(AnsweringConfigurationError, match="LoadedEmbeddingIndex"):
        AnsweringService(
            index="bad",  # type: ignore[arg-type]
            embedding_provider=embedding,
            chat_provider=chat,
        )
    with pytest.raises(AnsweringConfigurationError, match="embedding provider"):
        AnsweringService(
            index=index,
            embedding_provider="bad",  # type: ignore[arg-type]
            chat_provider=chat,
        )
    with pytest.raises(AnsweringConfigurationError, match="chat provider"):
        AnsweringService(
            index=index,
            embedding_provider=embedding,
            chat_provider="bad",  # type: ignore[arg-type]
        )
    with pytest.raises(AnsweringConfigurationError, match="GenerationConfig"):
        AnsweringService(
            index=index,
            embedding_provider=embedding,
            chat_provider=chat,
            generation_config="bad",  # type: ignore[arg-type]
        )
    with pytest.raises(AnsweringConfigurationError, match="RetrievalConfig"):
        AnsweringService(
            index=index,
            embedding_provider=embedding,
            chat_provider=chat,
            retrieval_config="bad",  # type: ignore[arg-type]
        )
    assert embedding.calls == []
    assert chat.calls == []
