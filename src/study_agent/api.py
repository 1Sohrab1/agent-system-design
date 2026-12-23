"""Minimal standard-library HTTP API for the grounded study agent.

The HTTP handlers are thin: validation and business logic live in
:class:`~study_agent.application.StudyAgentApplication`. No web framework or
network dependency is required. The default server binds locally when started
with ``python -m study_agent.api`` after an index and model selections exist.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Callable, Iterable, Sequence
from pathlib import Path
from typing import Any
from wsgiref.simple_server import make_server

from pydantic import ValidationError

from study_agent.answering.errors import (
    AnsweringError,
    AnsweringValidationError,
    CitationValidationError,
)
from study_agent.application import QuestionRequest, StudyAgentApplication
from study_agent.catalog.errors import ModelSelectionError
from study_agent.chat.errors import (
    ChatConfigurationError,
    ChatError,
    ChatInputError,
    ChatProviderError,
    ChatResponseError,
    ChatTimeoutError,
)
from study_agent.chat.provider import OpenRouterChatProvider
from study_agent.config.model_selection import (
    DEFAULT_MODEL_SELECTION_PATH,
    ModelSelectionStore,
)
from study_agent.config.settings import Settings, get_settings
from study_agent.conversation.errors import (
    ConversationError,
    ConversationNotFoundError,
    ConversationValidationError,
)
from study_agent.embeddings.errors import (
    EmbeddingConfigurationError,
    EmbeddingError,
    EmbeddingIndexError,
    EmbeddingInputError,
    EmbeddingManifestError,
    EmbeddingPersistenceError,
    EmbeddingProviderError,
    EmbeddingResponseError,
)
from study_agent.embeddings.loader import load_embedding_index
from study_agent.embeddings.provider import OpenRouterEmbeddingProvider
from study_agent.retrieval.errors import (
    RetrievalConfigurationError,
    RetrievalQueryError,
    RetrievalValidationError,
    SimilarityError,
)

MAX_REQUEST_BYTES = 64 * 1024

StartResponse = Callable[[str, list[tuple[str, str]]], object]
WsgiEnvironment = dict[str, Any]
WsgiApplication = Callable[[WsgiEnvironment, StartResponse], Iterable[bytes]]

_REASONS = {
    200: "OK",
    400: "Bad Request",
    404: "Not Found",
    405: "Method Not Allowed",
    413: "Payload Too Large",
    422: "Unprocessable Entity",
    500: "Internal Server Error",
    502: "Bad Gateway",
}


class _RequestFailure(Exception):
    def __init__(self, status_code: int, code: str, message: str) -> None:
        self.status_code = status_code
        self.code = code
        self.message = message
        super().__init__(message)


def create_wsgi_app(application: StudyAgentApplication) -> WsgiApplication:
    """Create a thin WSGI app around an injected application service."""

    if not isinstance(application, StudyAgentApplication):
        raise TypeError("application must be a StudyAgentApplication")

    def app(
        environ: WsgiEnvironment,
        start_response: StartResponse,
    ) -> Iterable[bytes]:
        method = str(environ.get("REQUEST_METHOD", "GET")).upper()
        path = str(environ.get("PATH_INFO", "/"))

        if path == "/health":
            if method != "GET":
                return _error_response(
                    start_response,
                    405,
                    "method_not_allowed",
                    "method not allowed",
                )
            return _json_response(
                start_response,
                200,
                application.health().model_dump(mode="json"),
            )

        if path == "/ask":
            if method != "POST":
                return _error_response(
                    start_response,
                    405,
                    "method_not_allowed",
                    "method not allowed",
                )
            try:
                body = _read_request_body(environ)
            except _RequestFailure as exc:
                return _error_response(
                    start_response,
                    exc.status_code,
                    exc.code,
                    exc.message,
                )
            try:
                payload: object = json.loads(body.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError):
                return _error_response(
                    start_response,
                    400,
                    "invalid_json",
                    "request body must be valid UTF-8 JSON",
                )
            if not isinstance(payload, dict):
                return _error_response(
                    start_response,
                    400,
                    "invalid_request",
                    "request body must be a JSON object",
                )
            try:
                request = QuestionRequest.model_validate(payload)
            except ValidationError as exc:
                return _error_response(
                    start_response,
                    422,
                    "invalid_request",
                    _validation_detail(exc),
                )
            try:
                response = application.ask(request)
            except Exception as exc:
                status_code, code, message = _map_exception(exc)
                return _error_response(start_response, status_code, code, message)
            return _json_response(
                start_response,
                200,
                response.model_dump(mode="json"),
            )

        return _error_response(start_response, 404, "not_found", "resource not found")

    return app


def _read_request_body(environ: WsgiEnvironment) -> bytes:
    raw_length = environ.get("CONTENT_LENGTH", "")
    stream = environ.get("wsgi.input")
    if stream is None or not callable(getattr(stream, "read", None)):
        raise _RequestFailure(400, "invalid_request", "request body is unavailable")
    if raw_length in ("", None):
        return b""
    try:
        length = int(str(raw_length))
    except ValueError as exc:
        raise _RequestFailure(400, "invalid_request", "invalid Content-Length") from exc
    if length < 0:
        raise _RequestFailure(400, "invalid_request", "invalid Content-Length")
    if length > MAX_REQUEST_BYTES:
        raise _RequestFailure(413, "payload_too_large", "request body is too large")
    data = stream.read(length)
    if not isinstance(data, (bytes, bytearray)):
        raise _RequestFailure(400, "invalid_request", "request body is not bytes")
    return bytes(data)


def _json_response(
    start_response: StartResponse,
    status_code: int,
    payload: object,
) -> list[bytes]:
    body = json.dumps(
        payload,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    reason = _REASONS.get(status_code, "Error")
    headers = [
        ("Content-Type", "application/json; charset=utf-8"),
        ("Content-Length", str(len(body))),
        ("Cache-Control", "no-store"),
    ]
    start_response(f"{status_code} {reason}", headers)
    return [body]


def _error_response(
    start_response: StartResponse,
    status_code: int,
    code: str,
    message: str,
) -> list[bytes]:
    return _json_response(
        start_response,
        status_code,
        {"error": {"code": code, "message": _safe_message(message)}},
    )


def _map_exception(exc: Exception) -> tuple[int, str, str]:
    if isinstance(exc, ConversationNotFoundError):
        return 404, "conversation_not_found", "conversation was not found"
    if isinstance(
        exc,
        (
            AnsweringValidationError,
            ConversationValidationError,
            RetrievalConfigurationError,
            RetrievalQueryError,
        ),
    ):
        return 422, "invalid_request", _safe_message(str(exc))
    if isinstance(
        exc,
        (
            CitationValidationError,
            ChatProviderError,
            ChatTimeoutError,
            ChatResponseError,
            EmbeddingProviderError,
            EmbeddingResponseError,
        ),
    ):
        code = (
            "invalid_generated_answer"
            if isinstance(exc, CitationValidationError)
            else "provider_error"
        )
        return 502, code, _safe_message(str(exc))
    if isinstance(
        exc,
        (
            AnsweringError,
            ChatConfigurationError,
            ChatError,
            ChatInputError,
            ConversationError,
            EmbeddingConfigurationError,
            EmbeddingError,
            EmbeddingIndexError,
            EmbeddingInputError,
            EmbeddingManifestError,
            EmbeddingPersistenceError,
            RetrievalValidationError,
            SimilarityError,
        ),
    ):
        return 500, "internal_error", "internal application error"
    return 500, "internal_error", "internal application error"


def _validation_detail(exc: ValidationError) -> str:
    errors = exc.errors()
    if not errors:
        return "request validation failed"
    first = errors[0]
    location = ".".join(str(part) for part in first.get("loc", ()))
    message = str(first.get("msg", "request validation failed"))
    detail = f"{location}: {message}" if location else message
    return _safe_message(detail)


def _safe_message(value: str) -> str:
    cleaned = "".join(character if character.isprintable() else " " for character in value)
    cleaned = " ".join(cleaned.split())
    if len(cleaned) > 300:
        return cleaned[:300] + "..."
    return cleaned


def build_api_parser() -> argparse.ArgumentParser:
    """Build the parser for the optional local HTTP API server."""

    parser = argparse.ArgumentParser(
        prog="python -m study_agent.api",
        description="Serve the grounded study agent over a local WSGI HTTP API.",
    )
    parser.add_argument(
        "--index-path",
        type=Path,
        required=True,
        help="Path to a validated embeddings JSONL index.",
    )
    parser.add_argument(
        "--chunks-path",
        type=Path,
        required=True,
        help="Path to the validated chunks JSONL source for the index.",
    )
    parser.add_argument(
        "--selection-file",
        type=Path,
        default=DEFAULT_MODEL_SELECTION_PATH,
        help="Local JSON file for persisted model selections.",
    )
    parser.add_argument("--host", default="127.0.0.1", help="Bind host.")
    parser.add_argument("--port", type=int, default=8000, help="Bind port.")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Start the local HTTP server with explicitly loaded configuration."""

    parser = build_api_parser()
    args = parser.parse_args(argv)
    try:
        settings: Settings = get_settings()
        store = ModelSelectionStore(args.selection_file)
        loaded = load_embedding_index(args.index_path, args.chunks_path)
        embedding_provider = OpenRouterEmbeddingProvider.from_selection(settings, store=store)
        chat_provider = OpenRouterChatProvider.from_selection(settings, store=store)
        application = StudyAgentApplication(
            index=loaded,
            embedding_provider=embedding_provider,
            chat_provider=chat_provider,
        )
        wsgi_app = create_wsgi_app(application)
        with make_server(args.host, args.port, wsgi_app) as server:
            print(
                f"Listening on http://{args.host}:{args.port}",
                file=sys.stdout,
            )
            server.serve_forever()
    except (
        AnsweringError,
        ChatError,
        ConversationError,
        EmbeddingError,
        ModelSelectionError,
    ) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 0
    return 0


__all__ = ["create_wsgi_app", "main"]

if __name__ == "__main__":
    raise SystemExit(main())
