from __future__ import annotations

import json
from io import StringIO
from pathlib import Path

import pytest
from pydantic import SecretStr

from study_agent.chat import ChatProviderError
from study_agent.cli import build_parser, run_cli
from study_agent.config import ModelSelection, ModelSelectionStore
from study_agent.conversation import InMemoryConversationStore
from study_agent.embeddings import EmbeddingHttpResponse, EmbeddingProviderError
from support import (
    MODEL,
    FakeChatProvider,
    FakeEmbeddingProvider,
    FakePostTransport,
    chat_response,
    embedding_batch,
    make_chunk,
    make_index,
    settings,
)

_API_KEY = "super-secret-cli-chat-key"


def _run(
    argv: list[str],
    *,
    embedding_provider: FakeEmbeddingProvider | None = None,
    chat_provider: FakeChatProvider | None = None,
    embedding_transport: FakePostTransport | None = None,
    chat_transport: FakePostTransport | None = None,
    store: ModelSelectionStore | None = None,
    conversation_store: InMemoryConversationStore | None = None,
    inputs: list[str] | None = None,
):
    output = StringIO()
    errors = StringIO()
    remaining = list(inputs or [])

    def next_input(prompt: str) -> str:
        if not remaining:
            raise EOFError(prompt)
        return remaining.pop(0)

    status = run_cli(
        argv,
        settings=settings(api_key=SecretStr(_API_KEY)),
        embedding_provider=embedding_provider,
        chat_provider=chat_provider,
        embedding_transport=embedding_transport,
        chat_transport=chat_transport,
        store=store if store is not None else ModelSelectionStore(Path("/nonexistent/store.json")),
        conversation_store=conversation_store,
        input_fn=next_input,
        output=output,
        error_output=errors,
    )
    return status, output.getvalue(), errors.getvalue()


def test_chat_parser_registers_command_and_help_without_network(
    capsys: pytest.CaptureFixture[str],
) -> None:
    parser = build_parser()
    args = parser.parse_args(
        [
            "chat",
            "index.jsonl",
            "chunks.jsonl",
            "question",
            "--conversation-id",
            "conv-1",
            "--top-k",
            "3",
            "--minimum-similarity",
            "0.5",
            "--max-evidence-count",
            "10",
        ],
    )
    assert args.command == "chat"
    assert args.index_path == Path("index.jsonl")
    assert args.chunks_jsonl == Path("chunks.jsonl")
    assert args.question == "question"
    assert args.conversation_id == "conv-1"
    assert args.top_k == 3
    assert args.minimum_similarity == 0.5
    assert args.max_evidence_count == 10

    with pytest.raises(SystemExit) as exc_info:
        parser.parse_args(["chat", "--help"])
    assert exc_info.value.code == 0
    help_output = capsys.readouterr().out
    assert "usage: study-agent chat" in help_output
    assert "--conversation-id" in help_output
    assert "--top-k" in help_output


def test_chat_one_shot_success_prints_answer_and_validated_citations(tmp_path: Path) -> None:
    chunk = make_chunk(
        "A flip-flop stores one bit of state.",
        index=0,
        page_start=12,
        page_end=13,
        heading_path=("Chapter 2", "Flip-Flops"),
    )
    fixture = make_index(tmp_path, (chunk,), ((1.0, 0.0),))
    embedding = FakeEmbeddingProvider(responses=[embedding_batch((1.0, 0.0))])
    chat = FakeChatProvider(responses=[chat_response("پاسخ فارسی [E1]")])
    store = InMemoryConversationStore(id_factory=lambda: "conv-1")

    status, output, errors = _run(
        ["chat", str(fixture.index_path), str(fixture.chunks_path), "فلیپ‌فلاپ چیست؟"],
        embedding_provider=embedding,
        chat_provider=chat,
        conversation_store=store,
    )

    assert status == 0
    assert errors == ""
    assert embedding.calls == [("فلیپ‌فلاپ چیست؟",)]
    assert len(chat.calls) == 1
    assert "Status: answered" in output
    assert "Conversation: conv-1" in output
    assert "پاسخ فارسی [E1]" in output
    assert "Citations: 1" in output
    assert f"[E1] source=book.pdf pages=12-13 chunk_id={chunk.chunk_id}" in output
    assert _API_KEY not in output
    assert _API_KEY not in errors
    assert "Traceback" not in output
    assert "Traceback" not in errors


def test_chat_insufficient_evidence_exits_zero_without_chat_call(tmp_path: Path) -> None:
    chunk = make_chunk("Only evidence.", index=0)
    fixture = make_index(tmp_path, (chunk,), ((1.0, 0.0),))
    embedding = FakeEmbeddingProvider(responses=[embedding_batch((0.0, 0.0))])
    chat = FakeChatProvider()

    status, output, errors = _run(
        ["chat", str(fixture.index_path), str(fixture.chunks_path), "question"],
        embedding_provider=embedding,
        chat_provider=chat,
    )

    assert status == 0
    assert errors == ""
    assert embedding.calls == [("question",)]
    assert chat.calls == []
    assert "Status: insufficient_evidence" in output
    assert "Citations: 0" in output
    assert "شواهد" in output


def test_chat_missing_or_invalid_index_fails_clearly_without_provider_calls(
    tmp_path: Path,
) -> None:
    embedding = FakeEmbeddingProvider()
    chat = FakeChatProvider()

    status, output, errors = _run(
        [
            "chat",
            str(tmp_path / "missing.embeddings.jsonl"),
            str(tmp_path / "missing.chunks.jsonl"),
            "question",
        ],
        embedding_provider=embedding,
        chat_provider=chat,
    )

    assert status == 1
    assert output == ""
    assert "Error:" in errors
    assert "does not exist" in errors
    assert "Traceback" not in errors
    assert embedding.calls == []
    assert chat.calls == []

    chunk = make_chunk("Valid chunk.", index=0)
    fixture = make_index(tmp_path / "invalid", (chunk,), ((1.0, 0.0),))
    fixture.manifest_path.unlink()
    status, output, errors = _run(
        ["chat", str(fixture.index_path), str(fixture.chunks_path), "question"],
        embedding_provider=embedding,
        chat_provider=chat,
    )
    assert status == 1
    assert output == ""
    assert "Error:" in errors
    assert "manifest does not exist" in errors
    assert "Traceback" not in errors
    assert not fixture.manifest_path.exists()
    assert embedding.calls == []
    assert chat.calls == []


def test_chat_provider_failure_and_invalid_citations_are_clean_errors(tmp_path: Path) -> None:
    chunk = make_chunk("Evidence text.", index=0)
    fixture = make_index(tmp_path, (chunk,), ((1.0, 0.0),))

    embedding = FakeEmbeddingProvider(responses=[embedding_batch((1.0, 0.0))])
    chat = FakeChatProvider(
        responses=[ChatProviderError("synthetic failure", status_code=503)],
    )
    status, output, errors = _run(
        ["chat", str(fixture.index_path), str(fixture.chunks_path), "question"],
        embedding_provider=embedding,
        chat_provider=chat,
    )
    assert status == 1
    assert output == ""
    assert "Error:" in errors
    assert "HTTP 503" in errors
    assert "Traceback" not in errors
    assert _API_KEY not in errors
    assert len(chat.calls) == 1

    embedding = FakeEmbeddingProvider(responses=[embedding_batch((1.0, 0.0))])
    chat = FakeChatProvider(responses=[chat_response("پاسخ بدون ارجاع")])
    status, output, errors = _run(
        ["chat", str(fixture.index_path), str(fixture.chunks_path), "question"],
        embedding_provider=embedding,
        chat_provider=chat,
    )
    assert status == 1
    assert output == ""
    assert "Error:" in errors
    assert "Invalid answer citations" in errors
    assert "Traceback" not in errors


def test_chat_invalid_question_and_embedding_failure_are_clean(tmp_path: Path) -> None:
    chunk = make_chunk("Evidence text.", index=0)
    fixture = make_index(tmp_path, (chunk,), ((1.0, 0.0),))
    embedding = FakeEmbeddingProvider()
    chat = FakeChatProvider()

    status, output, errors = _run(
        ["chat", str(fixture.index_path), str(fixture.chunks_path), "   "],
        embedding_provider=embedding,
        chat_provider=chat,
    )
    assert status == 1
    assert output == ""
    assert "Error:" in errors
    assert "Invalid answering request" in errors
    assert "Traceback" not in errors
    assert embedding.calls == []
    assert chat.calls == []

    embedding = FakeEmbeddingProvider(
        responses=[EmbeddingProviderError("synthetic failure", status_code=503)],
    )
    status, output, errors = _run(
        ["chat", str(fixture.index_path), str(fixture.chunks_path), "question"],
        embedding_provider=embedding,
        chat_provider=chat,
    )
    assert status == 1
    assert output == ""
    assert "Embedding provider request failed" in errors
    assert "HTTP 503" in errors
    assert "Traceback" not in errors
    assert chat.calls == []


def test_chat_interactive_continues_conversation_and_exits_cleanly(tmp_path: Path) -> None:
    chunk = make_chunk("Evidence text.", index=0)
    fixture = make_index(tmp_path, (chunk,), ((1.0, 0.0),))
    embedding = FakeEmbeddingProvider(
        responses=[
            embedding_batch((1.0, 0.0)),
            embedding_batch((1.0, 0.0)),
        ],
    )
    chat = FakeChatProvider(
        responses=[
            chat_response("پاسخ اول [E1]"),
            chat_response("پاسخ دوم [E1]"),
        ],
    )
    store = InMemoryConversationStore(id_factory=lambda: "conv-1")

    status, output, errors = _run(
        ["chat", str(fixture.index_path), str(fixture.chunks_path)],
        embedding_provider=embedding,
        chat_provider=chat,
        conversation_store=store,
        inputs=["first question", "second question", "exit"],
    )

    assert status == 0
    assert errors == ""
    assert embedding.calls == [("first question",), ("second question",)]
    assert len(chat.calls) == 2
    assert [message.content for message in chat.calls[1][1:-1]] == [
        "first question",
        "پاسخ اول [E1]",
    ]
    assert output.count("Conversation: conv-1") == 2
    assert "پاسخ اول [E1]" in output
    assert "پاسخ دوم [E1]" in output
    assert len(store.get("conv-1").messages) == 4

    status, output, errors = _run(
        ["chat", str(fixture.index_path), str(fixture.chunks_path)],
        embedding_provider=FakeEmbeddingProvider(),
        chat_provider=FakeChatProvider(),
        inputs=[],
    )
    assert status == 0
    assert errors == ""


def test_chat_constructs_openrouter_providers_from_selection_offline(tmp_path: Path) -> None:
    chunk = make_chunk("Offline evidence text.", index=0)
    fixture = make_index(
        tmp_path,
        (chunk,),
        ((1.0, 0.0),),
        provider="openrouter",
    )
    store = ModelSelectionStore(tmp_path / "selection.json")
    store.save(
        ModelSelection(
            chat_model_id=MODEL,
            embedding_model_id=MODEL,
        ),
    )
    transport = FakePostTransport(
        outcomes=[
            EmbeddingHttpResponse(
                status_code=200,
                headers={"content-type": "application/json"},
                body=json.dumps(
                    {
                        "model": MODEL,
                        "data": [{"index": 0, "embedding": [1.0, 0.0]}],
                    },
                ).encode("utf-8"),
            ),
            EmbeddingHttpResponse(
                status_code=200,
                headers={"content-type": "application/json"},
                body=json.dumps(
                    {
                        "model": MODEL,
                        "choices": [
                            {
                                "index": 0,
                                "message": {
                                    "role": "assistant",
                                    "content": "پاسخ آفلاین [E1]",
                                },
                                "finish_reason": "stop",
                            },
                        ],
                    },
                ).encode("utf-8"),
            ),
        ],
    )

    status, output, errors = _run(
        ["chat", str(fixture.index_path), str(fixture.chunks_path), "offline question"],
        embedding_transport=transport,
        chat_transport=transport,
        store=store,
    )

    assert status == 0
    assert errors == ""
    assert len(transport.requests) == 2
    assert transport.requests[0][0].endswith("/embeddings")
    assert transport.requests[1][0].endswith("/chat/completions")
    assert "پاسخ آفلاین [E1]" in output
    assert "Citations: 1" in output
    assert _API_KEY not in output
    assert _API_KEY not in errors
    assert _API_KEY not in transport.requests[0][1]["Authorization"].replace(
        f"Bearer {_API_KEY}",
        "",
    )
