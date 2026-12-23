from __future__ import annotations

import json
from io import BytesIO
from pathlib import Path

import pytest

import study_agent.api as api_module
from study_agent.api import MAX_REQUEST_BYTES, build_api_parser, create_wsgi_app
from study_agent.application import StudyAgentApplication
from study_agent.chat import ChatProviderError
from study_agent.conversation import InMemoryConversationStore
from study_agent.embeddings import (
    EmbeddingProviderError,
    load_embedding_index,
)
from support import (
    FakeChatProvider,
    FakeEmbeddingProvider,
    chat_response,
    embedding_batch,
    make_chunk,
    make_index,
    settings,
)


def _application(
    tmp_path: Path,
    *,
    chat_responses: list[object] | None = None,
    embedding_responses: list[object] | None = None,
    store: InMemoryConversationStore | None = None,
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
    )
    return create_wsgi_app(application), embedding, chat, conversation_store, fixture


def _request(
    app,
    method: str,
    path: str,
    *,
    json_body: object | None = None,
    raw_body: bytes | None = None,
    content_length: str | None = None,
):
    body = raw_body
    if json_body is not None:
        body = json.dumps(json_body, ensure_ascii=False).encode("utf-8")
    if body is None:
        body = b""
    environ = {
        "REQUEST_METHOD": method,
        "PATH_INFO": path,
        "CONTENT_LENGTH": str(len(body)) if content_length is None else content_length,
        "wsgi.input": BytesIO(body),
    }
    captured: dict[str, object] = {}

    def start_response(status: str, headers: list[tuple[str, str]]) -> None:
        captured["status"] = status
        captured["headers"] = dict(headers)

    chunks = list(app(environ, start_response))
    response_body = b"".join(chunks)
    status = str(captured["status"])
    status_code = int(status.split(" ", maxsplit=1)[0])
    headers = captured["headers"]
    parsed = json.loads(response_body.decode("utf-8"))
    return status_code, headers, parsed, response_body.decode("utf-8")


def test_health_endpoint_reports_status_without_provider_calls(tmp_path: Path) -> None:
    app, embedding, chat, _, _ = _application(tmp_path)

    status, headers, payload, _ = _request(app, "GET", "/health")

    assert status == 200
    assert headers["Content-Type"] == "application/json; charset=utf-8"
    assert payload == {"index_chunks": 1, "index_records": 1, "status": "ok"}
    assert embedding.calls == []
    assert chat.calls == []


def test_valid_ask_request_returns_answer_and_validated_citations(tmp_path: Path) -> None:
    app, embedding, chat, store, fixture = _application(tmp_path)

    status, _, payload, raw = _request(
        app,
        "POST",
        "/ask",
        json_body={"question": "فلیپ‌فلاپ چیست؟"},
    )

    assert status == 200
    assert payload["status"] == "answered"
    assert payload["answer"] == "پاسخ فارسی [E1]"
    assert payload["conversation_id"] == "conv-1"
    assert payload["excluded_evidence_count"] == 0
    assert payload["citations"] == [
        {
            "chunk_id": fixture.chunks[0].chunk_id,
            "evidence_id": "E1",
            "page_end": 13,
            "page_start": 12,
            "source_filename": "book.pdf",
        },
    ]
    assert embedding.calls == [("فلیپ‌فلاپ چیست؟",)]
    assert len(chat.calls) == 1
    assert "Traceback" not in raw
    assert "sk-" not in raw
    assert len(store.get("conv-1").messages) == 2


def test_continuation_via_conversation_id_reuses_history(tmp_path: Path) -> None:
    ids = iter(["conv-1", "conv-2"])
    store = InMemoryConversationStore(id_factory=lambda: next(ids))
    app, embedding, chat, store, _ = _application(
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

    first_status, _, first, _ = _request(
        app,
        "POST",
        "/ask",
        json_body={"question": "پرسش اول"},
    )
    second_status, _, second, _ = _request(
        app,
        "POST",
        "/ask",
        json_body={
            "question": "پرسش دوم",
            "conversation_id": first["conversation_id"],
        },
    )

    assert first_status == 200
    assert second_status == 200
    assert first["conversation_id"] == "conv-1"
    assert second["conversation_id"] == "conv-1"
    assert embedding.calls == [("پرسش اول",), ("پرسش دوم",)]
    assert [message.content for message in chat.calls[1][1:-1]] == [
        "پرسش اول",
        "پاسخ اول [E1]",
    ]
    assert len(store.get("conv-1").messages) == 4


def test_invalid_requests_return_structured_errors_without_provider_calls(
    tmp_path: Path,
) -> None:
    app, embedding, chat, _, _ = _application(tmp_path)

    status, _, payload, _ = _request(app, "POST", "/ask", raw_body=b"{not json")
    assert status == 400
    assert payload["error"]["code"] == "invalid_json"

    status, _, payload, _ = _request(app, "POST", "/ask", json_body=["not", "object"])
    assert status == 400
    assert payload["error"]["code"] == "invalid_request"

    for body in [
        {},
        {"question": "   "},
        {"question": "q", "system": "client system prompt"},
        {"question": "q", "messages": [{"role": "system", "content": "x"}]},
        {"question": "q", "conversation_id": "   "},
    ]:
        status, _, payload, _ = _request(app, "POST", "/ask", json_body=body)
        assert status == 422
        assert payload["error"]["code"] == "invalid_request"
        assert "Traceback" not in payload["error"]["message"]

    status, _, payload, _ = _request(
        app,
        "POST",
        "/ask",
        json_body={"question": "q"},
        content_length=str(MAX_REQUEST_BYTES + 1),
    )
    assert status == 413
    assert payload["error"]["code"] == "payload_too_large"

    status, _, payload, _ = _request(app, "GET", "/ask")
    assert status == 405
    assert payload["error"]["code"] == "method_not_allowed"

    status, _, payload, _ = _request(app, "POST", "/health")
    assert status == 405

    status, _, payload, _ = _request(app, "GET", "/unknown")
    assert status == 404
    assert payload["error"]["code"] == "not_found"

    assert embedding.calls == []
    assert chat.calls == []


def test_missing_conversation_returns_not_found_without_provider_calls(tmp_path: Path) -> None:
    app, embedding, chat, _, _ = _application(tmp_path)

    status, _, payload, _ = _request(
        app,
        "POST",
        "/ask",
        json_body={"question": "q", "conversation_id": "missing"},
    )

    assert status == 404
    assert payload["error"]["code"] == "conversation_not_found"
    assert embedding.calls == []
    assert chat.calls == []


def test_insufficient_evidence_returns_abstention_without_chat_call(tmp_path: Path) -> None:
    app, embedding, chat, store, _ = _application(
        tmp_path,
        embedding_responses=[embedding_batch((0.0, 0.0))],
    )

    status, _, payload, _ = _request(
        app,
        "POST",
        "/ask",
        json_body={"question": "q"},
    )

    assert status == 200
    assert payload["status"] == "insufficient_evidence"
    assert payload["citations"] == []
    assert payload["answer"]
    assert len(embedding.calls) == 1
    assert chat.calls == []
    assert len(store.get("conv-1").messages) == 2


def test_provider_and_citation_errors_are_sanitized(tmp_path: Path) -> None:
    app, _, _, _, _ = _application(
        tmp_path / "chat",
        chat_responses=[ChatProviderError("synthetic failure", status_code=503)],
    )
    status, _, payload, raw = _request(app, "POST", "/ask", json_body={"question": "q"})
    assert status == 502
    assert payload["error"]["code"] == "provider_error"
    assert "HTTP 503" in payload["error"]["message"]
    assert "Traceback" not in raw
    assert "sk-" not in raw

    app, _, _, _, _ = _application(
        tmp_path / "embedding",
        embedding_responses=[EmbeddingProviderError("synthetic failure", status_code=503)],
    )
    status, _, payload, _ = _request(app, "POST", "/ask", json_body={"question": "q"})
    assert status == 502
    assert payload["error"]["code"] == "provider_error"
    assert "HTTP 503" in payload["error"]["message"]

    app, _, _, _, _ = _application(
        tmp_path / "citation",
        chat_responses=[chat_response("پاسخ بدون ارجاع")],
    )
    status, _, payload, _ = _request(app, "POST", "/ask", json_body={"question": "q"})
    assert status == 502
    assert payload["error"]["code"] == "invalid_generated_answer"
    assert "citation" in payload["error"]["message"].lower()


def test_unexpected_exception_leaks_no_secret_or_stack_trace(tmp_path: Path) -> None:
    app, _, _, _, _ = _application(
        tmp_path,
        chat_responses=[RuntimeError("boom super-secret-key and /home/private/path")],
    )

    status, _, payload, raw = _request(app, "POST", "/ask", json_body={"question": "q"})

    assert status == 500
    assert payload["error"]["code"] == "internal_error"
    assert payload["error"]["message"] == "internal application error"
    assert "super-secret-key" not in raw
    assert "/home/private/path" not in raw
    assert "Traceback" not in raw
    assert "RuntimeError" not in raw


def test_api_startup_fails_clearly_for_missing_or_invalid_index(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr(api_module, "get_settings", lambda: settings())
    missing_index = tmp_path / "missing.embeddings.jsonl"
    missing_chunks = tmp_path / "missing.chunks.jsonl"

    assert (
        api_module.main(
            [
                "--index-path",
                str(missing_index),
                "--chunks-path",
                str(missing_chunks),
                "--selection-file",
                str(tmp_path / "selection.json"),
            ],
        )
        == 1
    )
    captured = capsys.readouterr()
    assert "Error:" in captured.err
    assert "does not exist" in captured.err
    assert "Traceback" not in captured.err

    chunk = make_chunk("Valid chunk.", index=0)
    fixture = make_index(tmp_path / "invalid", (chunk,), ((1.0, 0.0),))
    fixture.manifest_path.unlink()
    assert (
        api_module.main(
            [
                "--index-path",
                str(fixture.index_path),
                "--chunks-path",
                str(fixture.chunks_path),
                "--selection-file",
                str(tmp_path / "selection.json"),
            ],
        )
        == 1
    )
    captured = capsys.readouterr()
    assert "Error:" in captured.err
    assert "manifest does not exist" in captured.err
    assert "Traceback" not in captured.err
    assert not fixture.manifest_path.exists()


def test_api_factory_rejects_invalid_application_and_parser_help(
    capsys: pytest.CaptureFixture[str],
) -> None:
    with pytest.raises(TypeError, match="StudyAgentApplication"):
        create_wsgi_app("not an app")  # type: ignore[arg-type]

    parser = build_api_parser()
    with pytest.raises(SystemExit) as exc_info:
        parser.parse_args(["--help"])
    assert exc_info.value.code == 0
    assert "--index-path" in capsys.readouterr().out
