"""Retrieval-first answer-generation orchestration.

The service composes existing query embedding, retrieval, prompt assembly,
chat completion, and citation validation. It accepts injected dependencies and
never constructs providers or loads indexes implicitly.
"""

from __future__ import annotations

from collections.abc import Sequence

from study_agent.answering.citations import resolve_citations
from study_agent.answering.config import GenerationConfig
from study_agent.answering.errors import AnsweringConfigurationError
from study_agent.answering.models import AnswerResult, AnswerStatus
from study_agent.answering.prompt import build_prompt, validate_question
from study_agent.chat.errors import ChatResponseError
from study_agent.chat.models import ChatResponse
from study_agent.chat.provider import ChatProvider
from study_agent.conversation.models import ConversationMessage
from study_agent.conversation.validation import validate_conversation_messages
from study_agent.embeddings.loader import LoadedEmbeddingIndex
from study_agent.embeddings.provider import EmbeddingProvider
from study_agent.retrieval.config import RetrievalConfig
from study_agent.retrieval.engine import RetrievalStatus, retrieve_chunks
from study_agent.retrieval.query import embed_query

NO_RELEVANT_RESULTS_ANSWER = "بر پایهٔ شواهد بازیابی‌شده، مطلب مرتبطی برای پاسخ به این پرسش پیدا نشد."
INSUFFICIENT_EVIDENCE_ANSWER = "شواهد بازیابی‌شده برای پاسخ به این پرسش کافی نیست."


class AnsweringService:
    """Generate one grounded answer from validated local evidence."""

    def __init__(
        self,
        *,
        index: LoadedEmbeddingIndex,
        embedding_provider: EmbeddingProvider,
        chat_provider: ChatProvider,
        generation_config: GenerationConfig | None = None,
        retrieval_config: RetrievalConfig | None = None,
    ) -> None:
        if not isinstance(index, LoadedEmbeddingIndex):
            raise AnsweringConfigurationError("index must be a LoadedEmbeddingIndex")
        if not callable(getattr(embedding_provider, "embed", None)):
            raise AnsweringConfigurationError(
                "embedding provider must provide an embed method",
            )
        if not callable(getattr(chat_provider, "complete", None)):
            raise AnsweringConfigurationError("chat provider must provide a complete method")
        if generation_config is not None and not isinstance(
            generation_config,
            GenerationConfig,
        ):
            raise AnsweringConfigurationError(
                "generation config must be a GenerationConfig",
            )
        if retrieval_config is not None and not isinstance(retrieval_config, RetrievalConfig):
            raise AnsweringConfigurationError(
                "retrieval config must be a RetrievalConfig",
            )

        self._index = index
        self._embedding_provider = embedding_provider
        self._chat_provider = chat_provider
        self._generation_config = (
            generation_config if generation_config is not None else GenerationConfig()
        )
        self._retrieval_config = (
            retrieval_config if retrieval_config is not None else RetrievalConfig()
        )

    def answer(
        self,
        question: str,
        *,
        history: Sequence[ConversationMessage] = (),
    ) -> AnswerResult:
        """Run validation, query embedding, retrieval, generation, and citations."""

        validated_question = validate_question(question, self._generation_config)
        validated_history = validate_conversation_messages(history)

        query_embedding = embed_query(
            validated_question,
            self._embedding_provider,
            expected_provider=self._index.manifest.provider,
            expected_model=self._index.manifest.requested_model,
            expected_returned_model=self._index.manifest.returned_model,
            expected_dimensions=self._index.manifest.dimensions,
        )
        retrieval = retrieve_chunks(
            query_embedding.vector,
            self._index,
            config=self._retrieval_config,
        )

        if retrieval.status is RetrievalStatus.NO_RELEVANT_RESULTS:
            return AnswerResult(
                status=AnswerStatus.NO_RELEVANT_RESULTS,
                answer=NO_RELEVANT_RESULTS_ANSWER,
                citations=(),
                excluded_evidence_count=0,
            )
        if retrieval.status is RetrievalStatus.INSUFFICIENT_EVIDENCE:
            return AnswerResult(
                status=AnswerStatus.INSUFFICIENT_EVIDENCE,
                answer=INSUFFICIENT_EVIDENCE_ANSWER,
                citations=(),
                excluded_evidence_count=0,
            )

        assembly = build_prompt(
            validated_question,
            retrieval.results,
            history=validated_history,
            config=self._generation_config,
        )
        excluded_count = len(assembly.excluded_evidence_chunk_ids)
        if not assembly.evidence:
            return AnswerResult(
                status=AnswerStatus.INSUFFICIENT_EVIDENCE,
                answer=INSUFFICIENT_EVIDENCE_ANSWER,
                citations=(),
                excluded_evidence_count=excluded_count,
            )

        response = self._chat_provider.complete(assembly.messages)
        if not isinstance(response, ChatResponse):
            raise ChatResponseError("chat provider returned an invalid response")

        citations = resolve_citations(response.content, assembly.evidence)
        return AnswerResult(
            status=AnswerStatus.ANSWERED,
            answer=response.content,
            citations=citations,
            excluded_evidence_count=excluded_count,
        )


__all__ = [
    "INSUFFICIENT_EVIDENCE_ANSWER",
    "NO_RELEVANT_RESULTS_ANSWER",
    "AnsweringService",
]
