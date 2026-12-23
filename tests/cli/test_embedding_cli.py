from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass, field
from io import StringIO
from pathlib import Path

import pytest
from pydantic import SecretStr

import study_agent.cli.embedding_commands as embedding_commands_module
import study_agent.embeddings.pipeline as pipeline_module
from study_agent.chunking import Chunk, ChunkContentKind, ChunkSourcePage
from study_agent.chunking.splitter import CHUNKING_VERSION, make_chunk_id
from study_agent.cli import build_parser, run_cli
from study_agent.config import ModelSelection, ModelSelectionStore, Settings
from study_agent.embeddings import (
    EMBEDDING_VERSION,
    EmbeddingBatch,
    EmbeddingCheckpoint,
    EmbeddingHttpResponse,
    EmbeddingManifestError,
    EmbeddingProviderError,
    EmbeddingRecord,
    EmbeddingVector,
    checkpoint_path_for,
    compute_input_sha256,
    manifest_path_for,
    read_embedding_manifest,
    read_embedding_records,
    run_embedding_pipeline,
)

_MODEL = "synthetic/embedding-model:free"
_BASE_URL = "https://openrouter.test/api/v1"
_API_KEY = "super-secret-embedding-cli-key"


@pytest.fixture(autouse=True)
def clear_openrouter_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    monkeypatch.delenv("OPENROUTER_BASE_URL", raising=False)


@dataclass
class FakeProvider:
    responses: list[object] = field(default_factory=list)
    model_id: str = _MODEL
    provider_name: str = "fake-provider"
    calls: list[tuple[str, ...]] = field(default_factory=list)

    def embed(self, texts: Sequence[str]) -> EmbeddingBatch:
        self.calls.append(tuple(texts))
        if not self.responses:
            raise AssertionError("unexpected provider request")
        outcome = self.responses.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome  # type: ignore[return-value]


@dataclass
class FakeEmbeddingTransport:
    outcomes: list[EmbeddingHttpResponse | Exception] = field(default_factory=list)
    requests: list[tuple[str, dict[str, str], bytes, float]] = field(default_factory=list)

    def post(
        self,
        url: str,
        headers: dict[str, str],
        body: bytes,
        timeout: float,
    ) -> EmbeddingHttpResponse:
        self.requests.append((url, dict(headers), body, timeout))
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


def _settings(*, api_key: SecretStr | None = None) -> Settings:
    return Settings(
        _env_file=None,
        openrouter_api_key=api_key,
        openrouter_base_url=_BASE_URL,
    )


def _source_pages(page_start: int, page_end: int) -> tuple[ChunkSourcePage, ...]:
    return tuple(
        ChunkSourcePage(
            page_number=page,
            source_raw_sha256=f"{page:064x}",
            line_start=1,
            line_end=1,
            char_start=0,
            char_end=1,
            extraction_warnings=(),
            cleaning_warnings=(),
        )
        for page in range(page_start, page_end + 1)
    )


def _chunk(
    text: str,
    *,
    index: int = 0,
    source_filename: str = "book.pdf",
    page_start: int = 1,
    page_end: int = 1,
    heading_path: tuple[str, ...] = (),
) -> Chunk:
    return Chunk(
        chunk_id=make_chunk_id(
            source_filename=source_filename,
            page_start=page_start,
            page_end=page_end,
            first_line_start=1,
            text=text,
            chunking_version=CHUNKING_VERSION,
        ),
        chunk_index=index,
        chunking_version=CHUNKING_VERSION,
        source_filename=source_filename,
        page_start=page_start,
        page_end=page_end,
        text=text,
        char_count=len(text),
        content_kind=ChunkContentKind.PROSE,
        heading_path=heading_path,
        overlap_chars=0,
        source_pages=_source_pages(page_start, page_end),
    )


def _write_chunk_file(path: Path, chunks: Sequence[Chunk]) -> Path:
    path.write_text(
        "\n".join(chunk.model_dump_json() for chunk in chunks) + "\n",
        encoding="utf-8",
    )
    return path


def _batch(
    *vectors: Sequence[float],
    indexes: tuple[int, ...] | None = None,
    model: str = _MODEL,
) -> EmbeddingBatch:
    vector_models = tuple(EmbeddingVector(vector) for vector in vectors)
    resolved_indexes = indexes if indexes is not None else tuple(range(len(vector_models)))
    return EmbeddingBatch(
        returned_model=model,
        dimensions=len(vector_models[0].root),
        vectors=vector_models,
        indexes=resolved_indexes,
    )


def _record_for_chunk(
    chunk: Chunk,
    vector: tuple[float, ...] = (0.1, 0.2),
    *,
    model: str = _MODEL,
    provider: str = "fake-provider",
) -> EmbeddingRecord:
    return EmbeddingRecord(
        embedding_version=EMBEDDING_VERSION,
        provider=provider,
        requested_model=model,
        returned_model=model,
        dimensions=len(vector),
        chunk_id=chunk.chunk_id,
        chunk_index=chunk.chunk_index,
        chunking_version=chunk.chunking_version,
        source_filename=chunk.source_filename,
        page_start=chunk.page_start,
        page_end=chunk.page_end,
        content_kind=chunk.content_kind,
        heading_path=chunk.heading_path,
        overlap_chars=chunk.overlap_chars,
        chunk_char_count=chunk.char_count,
        input_chars=len(chunk.text),
        input_sha256=compute_input_sha256(chunk.text),
        vector=EmbeddingVector(vector),
    )


def _write_checkpoint(path: Path, records: Sequence[EmbeddingRecord]) -> None:
    with EmbeddingCheckpoint.create(path) as writer:
        if records:
            writer.append_batch(records)


def _run(
    argv: list[str],
    *,
    settings: Settings | None = None,
    store: ModelSelectionStore | None = None,
    embedding_provider: FakeProvider | None = None,
    embedding_transport: FakeEmbeddingTransport | None = None,
) -> tuple[int, str, str]:
    output = StringIO()
    error_output = StringIO()
    status = run_cli(
        argv,
        settings=settings if settings is not None else _settings(),
        store=store if store is not None else ModelSelectionStore(),
        embedding_provider=embedding_provider,
        embedding_transport=embedding_transport,
        output=output,
        error_output=error_output,
    )
    return status, output.getvalue(), error_output.getvalue()


def _selected_store(path: Path, model_id: str = _MODEL) -> ModelSelectionStore:
    store = ModelSelectionStore(path)
    store.save(ModelSelection(embedding_model_id=model_id))
    return store


def test_embeddings_generate_command_is_registered_and_documented(
    capsys: pytest.CaptureFixture[str],
) -> None:
    parser = build_parser()
    args = parser.parse_args(
        ["embeddings", "generate", "chunks.jsonl", "--output", "out.jsonl", "--resume"],
    )

    assert args.command == "embeddings"
    assert args.embeddings_command == "generate"
    assert args.chunks_jsonl == Path("chunks.jsonl")
    assert args.output == Path("out.jsonl")
    assert args.resume is True
    assert "embeddings" in parser.format_help()

    with pytest.raises(SystemExit) as exc_info:
        parser.parse_args(["embeddings", "generate", "--help"])
    assert exc_info.value.code == 0
    help_output = capsys.readouterr().out
    assert "usage: study-agent embeddings generate" in help_output
    assert "chunks_jsonl" in help_output
    assert "--output" in help_output
    assert "--resume" in help_output


def test_fresh_generation_with_injected_provider_prints_summary(
    tmp_path: Path,
) -> None:
    chunks = (
        _chunk("First chunk text.", index=0),
        _chunk("Second chunk text.", index=1),
    )
    input_path = _write_chunk_file(tmp_path / "book.chunks.jsonl", chunks)
    output_path = tmp_path / "book.embeddings.jsonl"
    provider = FakeProvider(responses=[_batch([0.3, 0.4], [0.1, 0.2], indexes=(1, 0))])

    status, output, errors = _run(
        ["embeddings", "generate", str(input_path), "--output", str(output_path)],
        embedding_provider=provider,
    )

    assert status == 0
    assert errors == ""
    assert provider.calls == [("First chunk text.", "Second chunk text.")]
    assert f"Input: {input_path}" in output
    assert f"Output: {output_path}" in output
    assert "Total chunks: 2" in output
    assert "Newly embedded chunks: 2" in output
    assert "Resumed chunks: 0" in output
    assert "Provider: fake-provider" in output
    assert f"Requested model: {_MODEL}" in output
    assert f"Returned model: {_MODEL}" in output
    assert "Dimensions: 2" in output
    assert "Provider requests: 1" in output
    assert not checkpoint_path_for(output_path).exists()
    assert read_embedding_records(output_path) == (
        _record_for_chunk(chunks[0], (0.1, 0.2)),
        _record_for_chunk(chunks[1], (0.3, 0.4)),
    )


def test_generate_without_output_uses_default_output_path(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    chunk = _chunk("Default output text.", index=0)
    input_path = _write_chunk_file(tmp_path / "book.chunks.jsonl", (chunk,))
    default_output = tmp_path / "indexes" / "book.embeddings.jsonl"
    captured: dict[str, object] = {}

    def run_with_temp_default(
        chunks_jsonl: Path,
        provider: FakeProvider,
        *,
        output_path: Path | None = None,
        resume: bool = False,
    ) -> object:
        captured["output_path"] = output_path
        captured["resume"] = resume
        return run_embedding_pipeline(
            chunks_jsonl,
            provider,
            output_path=default_output,
            resume=resume,
        )

    monkeypatch.setattr(
        embedding_commands_module,
        "run_embedding_pipeline",
        run_with_temp_default,
    )
    provider = FakeProvider(responses=[_batch([0.5, 0.6])])

    status, output, errors = _run(
        ["embeddings", "generate", str(input_path)],
        embedding_provider=provider,
    )

    assert status == 0
    assert errors == ""
    assert captured == {"output_path": None, "resume": False}
    assert f"Output: {default_output}" in output
    assert default_output.is_file()


def test_generate_forwards_custom_output_path(tmp_path: Path) -> None:
    chunk = _chunk("Custom output text.", index=0)
    input_path = _write_chunk_file(tmp_path / "book.chunks.jsonl", (chunk,))
    custom_output = tmp_path / "custom" / "nested.embeddings.jsonl"
    provider = FakeProvider(responses=[_batch([0.7, 0.8])])

    status, output, errors = _run(
        ["embeddings", "generate", str(input_path), "--output", str(custom_output)],
        embedding_provider=provider,
    )

    assert status == 0
    assert errors == ""
    assert f"Output: {custom_output}" in output
    assert custom_output.is_file()
    assert not (tmp_path / "indexes").exists()
    assert read_embedding_records(custom_output)[0].chunk_id == chunk.chunk_id


def test_generate_resume_flag_validates_and_completes_checkpoint(
    tmp_path: Path,
) -> None:
    chunks = (
        _chunk("First chunk text.", index=0),
        _chunk("Second chunk text.", index=1),
        _chunk("Third chunk text.", index=2),
    )
    input_path = _write_chunk_file(tmp_path / "book.chunks.jsonl", chunks)
    output_path = tmp_path / "book.embeddings.jsonl"
    checkpoint = checkpoint_path_for(output_path)
    _write_checkpoint(
        checkpoint,
        (
            _record_for_chunk(chunks[0], (0.1, 0.2)),
            _record_for_chunk(chunks[1], (0.3, 0.4)),
        ),
    )
    provider = FakeProvider(responses=[_batch([0.5, 0.6])])

    status, output, errors = _run(
        [
            "embeddings",
            "generate",
            str(input_path),
            "--output",
            str(output_path),
            "--resume",
        ],
        embedding_provider=provider,
    )

    assert status == 0
    assert errors == ""
    assert provider.calls == [("Third chunk text.",)]
    assert "Total chunks: 3" in output
    assert "Newly embedded chunks: 1" in output
    assert "Resumed chunks: 2" in output
    assert "Provider requests: 1" in output
    assert not checkpoint.exists()
    assert read_embedding_records(output_path) == (
        _record_for_chunk(chunks[0], (0.1, 0.2)),
        _record_for_chunk(chunks[1], (0.3, 0.4)),
        _record_for_chunk(chunks[2], (0.5, 0.6)),
    )


def test_generate_reports_missing_input_without_provider_calls(
    tmp_path: Path,
) -> None:
    missing = tmp_path / "missing.chunks.jsonl"
    provider = FakeProvider()

    status, output, errors = _run(
        [
            "embeddings",
            "generate",
            str(missing),
            "--output",
            str(tmp_path / "out.embeddings.jsonl"),
        ],
        embedding_provider=provider,
    )

    assert status == 1
    assert output == ""
    assert "Error:" in errors
    assert "does not exist" in errors
    assert "chunking pipeline first" in errors
    assert "Traceback" not in errors
    assert provider.calls == []


def test_generate_reports_invalid_chunk_jsonl_without_provider_calls(
    tmp_path: Path,
) -> None:
    input_path = tmp_path / "broken.chunks.jsonl"
    input_path.write_text('{"not": "a chunk"}\n', encoding="utf-8")
    provider = FakeProvider()

    status, output, errors = _run(
        [
            "embeddings",
            "generate",
            str(input_path),
            "--output",
            str(tmp_path / "out.embeddings.jsonl"),
        ],
        embedding_provider=provider,
    )

    assert status == 1
    assert output == ""
    assert "Error:" in errors
    assert "Cannot embed input" in errors
    assert "Traceback" not in errors
    assert provider.calls == []


def test_generate_reports_missing_model_selection(tmp_path: Path) -> None:
    input_path = _write_chunk_file(tmp_path / "book.chunks.jsonl", (_chunk("Text."),))
    output_path = tmp_path / "out.embeddings.jsonl"
    store = ModelSelectionStore(tmp_path / "selection.json")
    transport = FakeEmbeddingTransport()

    status, output, errors = _run(
        ["embeddings", "generate", str(input_path), "--output", str(output_path)],
        settings=_settings(api_key=SecretStr(_API_KEY)),
        store=store,
        embedding_transport=transport,
    )

    assert status == 1
    assert output == ""
    assert "no embedding model is selected" in errors
    assert "Traceback" not in errors
    assert transport.requests == []
    assert not output_path.exists()


def test_generate_reports_missing_api_configuration(tmp_path: Path) -> None:
    input_path = _write_chunk_file(tmp_path / "book.chunks.jsonl", (_chunk("Text."),))
    output_path = tmp_path / "out.embeddings.jsonl"
    store = _selected_store(tmp_path / "selection.json")
    transport = FakeEmbeddingTransport()

    status, output, errors = _run(
        ["embeddings", "generate", str(input_path), "--output", str(output_path)],
        settings=_settings(api_key=None),
        store=store,
        embedding_transport=transport,
    )

    assert status == 1
    assert output == ""
    assert "OPENROUTER_API_KEY is not configured" in errors
    assert "Traceback" not in errors
    assert transport.requests == []
    assert not output_path.exists()


def test_generate_refuses_to_overwrite_existing_output(tmp_path: Path) -> None:
    input_path = _write_chunk_file(tmp_path / "book.chunks.jsonl", (_chunk("Text."),))
    output_path = tmp_path / "book.embeddings.jsonl"
    output_path.write_text("KEEP EXISTING\n", encoding="utf-8")
    provider = FakeProvider()

    status, output, errors = _run(
        ["embeddings", "generate", str(input_path), "--output", str(output_path)],
        embedding_provider=provider,
    )

    assert status == 1
    assert output == ""
    assert "already exists" in errors
    assert "Traceback" not in errors
    assert output_path.read_text(encoding="utf-8") == "KEEP EXISTING\n"
    assert provider.calls == []


def test_generate_resume_reports_missing_checkpoint(tmp_path: Path) -> None:
    input_path = _write_chunk_file(tmp_path / "book.chunks.jsonl", (_chunk("Text."),))
    output_path = tmp_path / "book.embeddings.jsonl"
    provider = FakeProvider()

    status, output, errors = _run(
        [
            "embeddings",
            "generate",
            str(input_path),
            "--output",
            str(output_path),
            "--resume",
        ],
        embedding_provider=provider,
    )

    assert status == 1
    assert output == ""
    assert "cannot resume" in errors
    assert "Traceback" not in errors
    assert provider.calls == []
    assert not output_path.exists()


def test_generate_reports_corrupted_checkpoint_without_modifying_it(
    tmp_path: Path,
) -> None:
    chunk = _chunk("Text.", index=0)
    input_path = _write_chunk_file(tmp_path / "book.chunks.jsonl", (chunk,))
    output_path = tmp_path / "book.embeddings.jsonl"
    checkpoint = checkpoint_path_for(output_path)
    checkpoint.write_text(
        _record_for_chunk(chunk).model_dump_json() + '\n{"chunk_id": "incomplete',
        encoding="utf-8",
    )
    before = checkpoint.read_bytes()
    provider = FakeProvider()

    status, output, errors = _run(
        [
            "embeddings",
            "generate",
            str(input_path),
            "--output",
            str(output_path),
            "--resume",
        ],
        embedding_provider=provider,
    )

    assert status == 1
    assert output == ""
    assert "Embedding persistence failed" in errors
    assert "not a valid embedding record" in errors
    assert "Traceback" not in errors
    assert checkpoint.read_bytes() == before
    assert not output_path.exists()
    assert provider.calls == []


def test_generate_provider_failure_is_nonzero_and_retains_checkpoint(
    tmp_path: Path,
) -> None:
    chunk = _chunk("Provider failure text.", index=0)
    input_path = _write_chunk_file(tmp_path / "book.chunks.jsonl", (chunk,))
    output_path = tmp_path / "book.embeddings.jsonl"
    checkpoint = checkpoint_path_for(output_path)
    failure = EmbeddingProviderError("synthetic provider failure", status_code=503)
    provider = FakeProvider(responses=[failure])

    status, output, errors = _run(
        ["embeddings", "generate", str(input_path), "--output", str(output_path)],
        embedding_provider=provider,
    )

    assert status == 1
    assert output == ""
    assert "Embedding provider request failed" in errors
    assert "HTTP 503" in errors
    assert "Traceback" not in errors
    assert checkpoint.is_file()
    assert not output_path.exists()
    assert read_embedding_records(checkpoint) == ()


def test_generate_constructs_openrouter_provider_from_selection_offline(
    tmp_path: Path,
) -> None:
    chunk = _chunk("Provider construction text.", index=0)
    input_path = _write_chunk_file(tmp_path / "book.chunks.jsonl", (chunk,))
    output_path = tmp_path / "book.embeddings.jsonl"
    store = _selected_store(tmp_path / "selection.json")
    response = EmbeddingHttpResponse(
        status_code=200,
        headers={"content-type": "application/json"},
        body=json.dumps(
            {
                "model": _MODEL,
                "data": [{"index": 0, "embedding": [0.9, 0.8, 0.7]}],
            },
        ).encode("utf-8"),
    )
    transport = FakeEmbeddingTransport(outcomes=[response])

    status, output, errors = _run(
        ["embeddings", "generate", str(input_path), "--output", str(output_path)],
        settings=_settings(api_key=SecretStr(_API_KEY)),
        store=store,
        embedding_transport=transport,
    )

    assert status == 0
    assert errors == ""
    assert "Provider: openrouter" in output
    assert f"Requested model: {_MODEL}" in output
    assert f"Returned model: {_MODEL}" in output
    assert "Dimensions: 3" in output
    assert "Provider requests: 1" in output
    assert _API_KEY not in output
    assert _API_KEY not in errors
    assert len(transport.requests) == 1
    url, headers, body, _ = transport.requests[0]
    assert url == f"{_BASE_URL}/embeddings"
    assert headers["Authorization"] == f"Bearer {_API_KEY}"
    assert json.loads(body)["model"] == _MODEL
    assert read_embedding_records(output_path)[0].vector == EmbeddingVector((0.9, 0.8, 0.7))


def test_generate_provider_error_does_not_print_secrets_or_response_body(
    tmp_path: Path,
) -> None:
    chunk = _chunk("Secret provider failure text.", index=0)
    input_path = _write_chunk_file(tmp_path / "book.chunks.jsonl", (chunk,))
    output_path = tmp_path / "book.embeddings.jsonl"
    store = _selected_store(tmp_path / "selection.json")
    response_body_secret = "raw-provider-body-secret"
    transport = FakeEmbeddingTransport(
        outcomes=[
            EmbeddingHttpResponse(
                status_code=401,
                headers={"content-type": "application/json"},
                body=json.dumps({"error": response_body_secret}).encode("utf-8"),
            ),
        ],
    )

    status, output, errors = _run(
        ["embeddings", "generate", str(input_path), "--output", str(output_path)],
        settings=_settings(api_key=SecretStr(_API_KEY)),
        store=store,
        embedding_transport=transport,
    )

    assert status == 1
    assert output == ""
    assert "authentication failed" in errors
    assert "HTTP 401" in errors
    assert "Traceback" not in errors
    assert _API_KEY not in errors
    assert _API_KEY not in output
    assert response_body_secret not in errors
    assert response_body_secret not in output
    assert not output_path.exists()
    assert len(transport.requests) == 1


def test_generate_resume_recovers_manifest_after_publication_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    chunk = _chunk("CLI recovery chunk text.", index=0)
    input_path = _write_chunk_file(tmp_path / "book.chunks.jsonl", (chunk,))
    output_path = tmp_path / "book.embeddings.jsonl"
    manifest_path = manifest_path_for(output_path)
    provider = FakeProvider(responses=[_batch([0.1, 0.2])])

    def fail_manifest(*_: object) -> None:
        raise EmbeddingManifestError(manifest_path, "synthetic manifest failure")

    with monkeypatch.context() as patch:
        patch.setattr(pipeline_module, "write_embedding_manifest", fail_manifest)
        status, output, errors = _run(
            ["embeddings", "generate", str(input_path), "--output", str(output_path)],
            embedding_provider=provider,
        )

    assert status == 1
    assert output == ""
    assert "manifest publication failed" in errors
    assert "--resume" in errors
    assert "Traceback" not in errors
    assert output_path.is_file()
    assert not manifest_path.exists()
    assert not checkpoint_path_for(output_path).exists()
    assert provider.calls == [("CLI recovery chunk text.",)]
    published_bytes = output_path.read_bytes()

    recovery_provider = FakeProvider()
    status, output, errors = _run(
        [
            "embeddings",
            "generate",
            str(input_path),
            "--output",
            str(output_path),
            "--resume",
        ],
        embedding_provider=recovery_provider,
    )

    assert status == 0
    assert errors == ""
    assert recovery_provider.calls == []
    assert output_path.read_bytes() == published_bytes
    assert manifest_path.is_file()
    assert "Newly embedded chunks: 0" in output
    assert "Resumed chunks: 1" in output
    assert "Provider requests: 0" in output
    manifest = read_embedding_manifest(manifest_path)
    assert manifest.input_chunk_count == 1
    assert manifest.record_count == 1
