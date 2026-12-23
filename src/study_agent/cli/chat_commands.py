"""CLI handlers for grounded question answering and interactive chat."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import TextIO

from pydantic import ValidationError

from study_agent.answering.errors import AnsweringValidationError
from study_agent.application import AnswerResponse, QuestionRequest, StudyAgentApplication


@dataclass(frozen=True)
class ChatCommands:
    """Chat command handlers with an injected application and output streams."""

    application: StudyAgentApplication
    output: TextIO
    input_fn: Callable[[str], str] = input

    def _write(self, message: str) -> None:
        print(message, file=self.output)

    def _build_request(
        self,
        question: str,
        conversation_id: str | None,
    ) -> QuestionRequest:
        try:
            return QuestionRequest(
                question=question,
                conversation_id=conversation_id,
            )
        except ValidationError as exc:
            errors = exc.errors()
            detail = (
                str(errors[0].get("msg", "validation failed")) if errors else "validation failed"
            )
            raise AnsweringValidationError(detail) from exc

    def ask_once(
        self,
        question: str,
        *,
        conversation_id: str | None = None,
    ) -> int:
        """Ask one question, print the grounded result, and return success."""

        response = self.application.ask(
            self._build_request(question, conversation_id),
        )
        self._write_response(response)
        return 0

    def interactive(self, *, conversation_id: str | None = None) -> int:
        """Read questions until EOF, ``exit``, or ``quit``; history is in-memory."""

        self._write("Grounded chat using the validated local index.")
        self._write("Type 'exit' or 'quit' to stop.")
        active_conversation = conversation_id
        while True:
            try:
                raw_question = self.input_fn("Question: ")
            except EOFError:
                self._write("")
                return 0
            question = raw_question.strip()
            if not question:
                continue
            if question.lower() in {"exit", "quit"}:
                return 0
            response = self.application.ask(
                self._build_request(question, active_conversation),
            )
            active_conversation = response.conversation_id
            self._write_response(response)

    def _write_response(self, response: AnswerResponse) -> None:
        self._write(f"Status: {response.status.value}")
        self._write(f"Conversation: {response.conversation_id}")
        if response.excluded_evidence_count:
            self._write(f"Excluded evidence items: {response.excluded_evidence_count}")
        self._write("Answer:")
        self._write(response.answer)
        self._write(f"Citations: {len(response.citations)}")
        for position, citation in enumerate(response.citations, start=1):
            self._write(
                f"{position}. [{citation.evidence_id}] source={citation.source_filename} "
                f"pages={citation.page_range} chunk_id={citation.chunk_id}",
            )
