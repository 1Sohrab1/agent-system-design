from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass, field
from io import StringIO
from pathlib import Path

import pytest
from pydantic import SecretStr

from study_agent.chunking import Chunk, ChunkContentKind, ChunkSourcePage
from study_agent.chunking.splitter import CHUNKING_VERSION, make_chunk_id
from study_agent.cli import build_parser, run_cli
from study_agent.config import ModelSelection, ModelSelectionStore, Settings
from study_agent.embeddings import (
    EmbeddingBatch,
    EmbeddingHttpResponse,
    EmbeddingProviderError,
    EmbeddingRecord,
    EmbeddingVector,
    build_embedding_manifest,
    compute_input_file_sha256,
    compute_input_sha256,
    manifest_path_for,
    write_embedding_manifest,
)

_MODEL = "synthetic/embedding-model:free"
_PROVIDER = "fake-provider"
_BASE_URL = "https://offline.test/api/v1"


@dataclass
class FakeProvider:
    responses: list[object] = field(default_factory=list)
    model_id: str = _MODEL
    provider_name: str = _PROVIDER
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
    outcomes: list[EmbeddingHttpResponse] = field(default_factory=list)
    requests: list[tuple[str, dict[str, str], bytes, float]] = field(default_factory=list)

    def post(
        self,
        url: str,
        headers: dict[str, str],
        body: bytes,
        timeout: float,
    ) -> EmbeddingHttpResponse:
        self.requests.append((url, dict(headers), body, timeout))
        return self.outcomes.pop(0)


@dataclass(frozen=True)
class IndexFixture:
    chunks_path: Path
    index_path: Path
    manifest_path: Path
    chunks: tuple[Chunk, ...]
    records: tuple[EmbeddingRecord, ...]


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
    index: int,
    page_start: int = 1,
    page_end: int = 1,
    heading_path: tuple[str, ...] = (),
    content_kind: ChunkContentKind = ChunkContentKind.PROSE,
) -> Chunk:
    return Chunk(
        chunk_id=make_chunk_id(
            source_filename="book.pdf",
            page_start=page_start,
            page_end=page_end,
            first_line_start=1,
            text=text,
            chunking_version=CHUNKING_VERSION,
        ),
        chunk_index=index,
        chunking_version=CHUNKING_VERSION,
        source_filename="book.pdf",
        page_start=page_start,
        page_end=page_end,
        text=text,
        char_count=len(text),
        content_kind=content_kind,
        heading_path=heading_path,
        overlap_chars=0,
        source_pages=_source_pages(page_start, page_end),
    )


def _record_for_chunk(
    chunk: Chunk,
    vector: tuple[float, ...],
    *,
    provider: str = _PROVIDER,
) -> EmbeddingRecord:
    return EmbeddingRecord(
        embedding_version="1",
        provider=provider,
        requested_model=_MODEL,
        returned_model=_MODEL,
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


def _make_index(
    base_dir: Path,
    chunks: tuple[Chunk, ...],
    vectors: tuple[tuple[float, ...], ...],
    *,
    provider: str = _PROVIDER,
) -> IndexFixture:
    base_dir.mkdir(parents=True, exist_ok=True)
    chunks_path = base_dir / "book.chunks.jsonl"
    chunks_path.write_text(
        "\n".join(chunk.model_dump_json() for chunk in chunks) + "\n",
        encoding="utf-8",
    )
    records = tuple(
        _record_for_chunk(chunk, vector, provider=provider)
        for chunk, vector in zip(chunks, vectors, strict=True)
    )
    manifest = build_embedding_manifest(
        input_path=chunks_path,
        input_sha256=compute_input_file_sha256(chunks_path),
        chunks=chunks,
        records=records,
    )
    index_path = base_dir / "book.embeddings.jsonl"
    index_path.write_text(
        "\n".join(record.model_dump_json() for record in records) + "\n",
        encoding="utf-8",
    )
    manifest_path = manifest_path_for(index_path)
    write_embedding_manifest(manifest, manifest_path)
    return IndexFixture(
        chunks_path=chunks_path,
        index_path=index_path,
        manifest_path=manifest_path,
        chunks=chunks,
        records=records,
    )


def _batch(vector: Sequence[float], *, model: str = _MODEL) -> EmbeddingBatch:
    return EmbeddingBatch(
        returned_model=model,
        dimensions=len(vector),
        vectors=(EmbeddingVector(tuple(vector)),),
        indexes=(0,),
    )


def _run(
    argv: list[str],
    *,
    embedding_provider: FakeProvider | None = None,
    embedding_transport: FakeEmbeddingTransport | None = None,
    store: ModelSelectionStore | None = None,
    settings: Settings | None = None,
) -> tuple[int, str, str]:
    output = StringIO()
    errors = StringIO()
    status = run_cli(
        argv,
        settings=settings if settings is not None else _settings(),
        store=store if store is not None else ModelSelectionStore(),
        embedding_provider=embedding_provider,
        embedding_transport=embedding_transport,
        output=output,
        error_output=errors,
    )
    return status, output.getvalue(), errors.getvalue()


def test_inspect_and_validate_commands_are_registered_and_documented(
    capsys: pytest.CaptureFixture[str],
) -> None:
    parser = build_parser()
    inspect_args = parser.parse_args(["embeddings", "inspect", "index.jsonl"])
    validate_args = parser.parse_args(
        ["embeddings", "validate", "index.jsonl", "chunks.jsonl"],
    )
    query_args = parser.parse_args(
        [
            "retrieval",
            "query",
            "index.jsonl",
            "chunks.jsonl",
            "What is a flip-flop?",
            "--top-k",
            "3",
            "--minimum-similarity",
            "0.5",
            "--max-evidence-count",
            "10",
        ],
    )

    assert inspect_args.command == "embeddings"
    assert inspect_args.embeddings_command == "inspect"
    assert inspect_args.index_path == Path("index.jsonl")
    assert validate_args.embeddings_command == "validate"
    assert validate_args.chunks_jsonl == Path("chunks.jsonl")
    assert query_args.command == "retrieval"
    assert query_args.retrieval_command == "query"
    assert query_args.query == "What is a flip-flop?"
    assert query_args.top_k == 3
    assert query_args.minimum_similarity == 0.5
    assert query_args.max_evidence_count == 10

    with pytest.raises(SystemExit) as exc_info:
        parser.parse_args(["retrieval", "query", "--help"])
    assert exc_info.value.code == 0
    help_output = capsys.readouterr().out
    assert "usage: study-agent retrieval query" in help_output
    assert "--top-k" in help_output
    assert "--minimum-similarity" in help_output


def test_embeddings_inspect_prints_metadata_without_provider_or_chunk_access(
    tmp_path: Path,
) -> None:
    chunk = _chunk("Inspect-only chunk text.", index=0, heading_path=("Chapter 1",))
    fixture = _make_index(tmp_path, (chunk,), ((0.1, 0.2),))
    fixture.chunks_path.unlink()
    transport = FakeEmbeddingTransport()
    before = (fixture.index_path.read_bytes(), fixture.manifest_path.read_bytes())

    status, output, errors = _run(
        ["embeddings", "inspect", str(fixture.index_path)],
        embedding_transport=transport,
        settings=_settings(),
    )

    assert status == 0
    assert errors == ""
    assert transport.requests == []
    assert "Embedding index metadata:" in output
    assert f"Index: {fixture.index_path}" in output
    assert f"Manifest: {fixture.manifest_path}" in output
    assert f"Provider: {_PROVIDER}" in output
    assert f"Requested model: {_MODEL}" in output
    assert "Dimensions: 2" in output
    assert "Input chunks: 1" in output
    assert "Embedding records: 1" in output
    assert chunk.text not in output
    assert (fixture.index_path.read_bytes(), fixture.manifest_path.read_bytes()) == before


def test_embeddings_inspect_reports_missing_manifest_without_modification(
    tmp_path: Path,
) -> None:
    chunk = _chunk("Missing manifest chunk.", index=0)
    fixture = _make_index(tmp_path, (chunk,), ((0.1, 0.2),))
    fixture.manifest_path.unlink()

    status, output, errors = _run(["embeddings", "inspect", str(fixture.index_path)])

    assert status == 1
    assert output == ""
    assert "Error:" in errors
    assert "manifest does not exist" in errors
    assert "Traceback" not in errors
    assert not fixture.manifest_path.exists()


def test_embeddings_validate_succeeds_against_matching_chunk_source(
    tmp_path: Path,
) -> None:
    chunks = (
        _chunk("First validate chunk.", index=0, heading_path=("Chapter 1", "Section A")),
        _chunk("Second validate chunk.", index=1),
    )
    fixture = _make_index(tmp_path, chunks, ((0.1, 0.2), (0.3, 0.4)))
    before = {
        path: path.read_bytes()
        for path in (fixture.index_path, fixture.manifest_path, fixture.chunks_path)
    }
    transport = FakeEmbeddingTransport()

    status, output, errors = _run(
        [
            "embeddings",
            "validate",
            str(fixture.index_path),
            str(fixture.chunks_path),
        ],
        embedding_transport=transport,
        settings=_settings(),
    )

    assert status == 0
    assert errors == ""
    assert transport.requests == []
    assert "Embedding index is valid." in output
    assert f"Index: {fixture.index_path}" in output
    assert f"Chunk source: {fixture.chunks_path}" in output
    assert "Validated chunks: 2" in output
    assert "Validated records: 2" in output
    for chunk in chunks:
        assert chunk.text not in output
    for path, content in before.items():
        assert path.read_bytes() == content


def test_embeddings_validate_reports_mismatch_without_modifying_files(
    tmp_path: Path,
) -> None:
    chunk = _chunk("Validate mismatch chunk.", index=0)
    fixture = _make_index(tmp_path, (chunk,), ((0.1, 0.2),))
    fixture.chunks_path.write_bytes(fixture.chunks_path.read_bytes() + b"\n")
    before = {
        path: path.read_bytes()
        for path in (fixture.index_path, fixture.manifest_path, fixture.chunks_path)
    }

    status, output, errors = _run(
        [
            "embeddings",
            "validate",
            str(fixture.index_path),
            str(fixture.chunks_path),
        ],
    )

    assert status == 1
    assert output == ""
    assert "Error:" in errors
    assert "input_sha256 mismatch" in errors
    assert "Traceback" not in errors
    for path, content in before.items():
        assert path.read_bytes() == content


def test_retrieval_query_prints_ranked_evidence_and_embeds_only_query(
    tmp_path: Path,
) -> None:
    chunks = (
        _chunk(
            "First CLI exact evidence text.",
            index=0,
            page_start=1,
            page_end=2,
            heading_path=("Chapter 1", "Flip-Flops"),
        ),
        _chunk(
            "Second CLI evidence text.",
            index=1,
            page_start=3,
            page_end=3,
            heading_path=("Chapter 2",),
            content_kind=ChunkContentKind.CODE,
        ),
    )
    fixture = _make_index(tmp_path, chunks, ((1.0, 0.0), (0.0, 1.0)))
    provider = FakeProvider(responses=[_batch((1.0, 0.0))])

    status, output, errors = _run(
        [
            "retrieval",
            "query",
            str(fixture.index_path),
            str(fixture.chunks_path),
            "What is a flip-flop?",
            "--top-k",
            "1",
            "--minimum-similarity",
            "0.5",
        ],
        embedding_provider=provider,
    )

    assert status == 0
    assert errors == ""
    assert provider.calls == [("What is a flip-flop?",)]
    assert "Retrieval status: success" in output
    assert "Results: 1" in output
    assert f"chunk_id={chunks[0].chunk_id}" in output
    assert "source=book.pdf pages=1-2 kind=prose heading=Chapter 1 > Flip-Flops" in output
    assert "Evidence text:" in output
    assert "First CLI exact evidence text." in output
    assert chunks[1].text not in output


def test_retrieval_query_reports_no_relevant_results_and_insufficient_evidence(
    tmp_path: Path,
) -> None:
    chunk = _chunk("Only retrievable chunk text.", index=0)
    fixture = _make_index(tmp_path, (chunk,), ((1.0, 0.0),))

    none_provider = FakeProvider(responses=[_batch((0.0, 1.0))])
    status, output, errors = _run(
        [
            "retrieval",
            "query",
            str(fixture.index_path),
            str(fixture.chunks_path),
            "Orthogonal query",
            "--minimum-similarity",
            "0.5",
        ],
        embedding_provider=none_provider,
    )
    assert status == 0
    assert errors == ""
    assert none_provider.calls == [("Orthogonal query",)]
    assert "Retrieval status: no_relevant_results" in output
    assert "Results: 0" in output
    assert "No chunks met the minimum similarity threshold." in output
    assert chunk.text not in output

    zero_provider = FakeProvider(responses=[_batch((0.0, 0.0))])
    status, output, errors = _run(
        [
            "retrieval",
            "query",
            str(fixture.index_path),
            str(fixture.chunks_path),
            "Zero embedding query",
        ],
        embedding_provider=zero_provider,
    )
    assert status == 0
    assert errors == ""
    assert zero_provider.calls == [("Zero embedding query",)]
    assert "Retrieval status: insufficient_evidence" in output
    assert "zero norm" in output
    assert "Results: 0" in output
    assert chunk.text not in output


def test_retrieval_query_validates_index_and_parameters_before_provider_call(
    tmp_path: Path,
) -> None:
    chunk = _chunk("Parameter check text.", index=0)
    fixture = _make_index(tmp_path, (chunk,), ((1.0, 0.0),))
    provider = FakeProvider(responses=[_batch((1.0, 0.0))])

    status, output, errors = _run(
        [
            "retrieval",
            "query",
            str(fixture.index_path),
            str(fixture.chunks_path),
            "query",
            "--top-k",
            "0",
        ],
        embedding_provider=provider,
    )
    assert status == 1
    assert output == ""
    assert "Invalid retrieval configuration" in errors
    assert "Traceback" not in errors
    assert provider.calls == []

    fixture.manifest_path.unlink()
    status, output, errors = _run(
        [
            "retrieval",
            "query",
            str(fixture.index_path),
            str(fixture.chunks_path),
            "query",
        ],
        embedding_provider=provider,
    )
    assert status == 1
    assert output == ""
    assert "manifest does not exist" in errors
    assert "Traceback" not in errors
    assert provider.calls == []


def test_retrieval_query_rejects_mismatched_provider_metadata_before_request(
    tmp_path: Path,
) -> None:
    chunk = _chunk("Metadata check text.", index=0)
    fixture = _make_index(tmp_path, (chunk,), ((1.0, 0.0),))
    provider = FakeProvider(responses=[_batch((1.0, 0.0))], model_id="other/model")

    status, output, errors = _run(
        [
            "retrieval",
            "query",
            str(fixture.index_path),
            str(fixture.chunks_path),
            "query",
        ],
        embedding_provider=provider,
    )

    assert status == 1
    assert output == ""
    assert "model does not match the index manifest" in errors
    assert "Traceback" not in errors
    assert provider.calls == []


def test_retrieval_query_reports_provider_failure_without_traceback(
    tmp_path: Path,
) -> None:
    chunk = _chunk("Provider failure text.", index=0)
    fixture = _make_index(tmp_path, (chunk,), ((1.0, 0.0),))
    failure = EmbeddingProviderError("synthetic failure", status_code=503)
    provider = FakeProvider(responses=[failure])

    status, output, errors = _run(
        [
            "retrieval",
            "query",
            str(fixture.index_path),
            str(fixture.chunks_path),
            "query",
        ],
        embedding_provider=provider,
    )

    assert status == 1
    assert output == ""
    assert "Embedding provider request failed" in errors
    assert "HTTP 503" in errors
    assert "Traceback" not in errors
    assert provider.calls == [("query",)]


def test_retrieval_query_constructs_openrouter_provider_explicitly_offline(
    tmp_path: Path,
) -> None:
    chunk = _chunk("Offline retrieval target text.", index=0)
    fixture = _make_index(
        tmp_path,
        (chunk,),
        ((0.9, 0.8),),
        provider="openrouter",
    )
    store = ModelSelectionStore(tmp_path / "selection.json")
    store.save(ModelSelection(embedding_model_id=_MODEL))
    transport = FakeEmbeddingTransport(
        outcomes=[
            EmbeddingHttpResponse(
                status_code=200,
                headers={"content-type": "application/json"},
                body=json.dumps(
                    {
                        "model": _MODEL,
                        "data": [{"index": 0, "embedding": [0.9, 0.8]}],
                    },
                ).encode("utf-8"),
            ),
        ],
    )

    status, output, errors = _run(
        [
            "retrieval",
            "query",
            str(fixture.index_path),
            str(fixture.chunks_path),
            "offline query",
        ],
        settings=_settings(api_key=SecretStr("offline-cli-key")),
        store=store,
        embedding_transport=transport,
    )

    assert status == 0
    assert errors == ""
    assert "Retrieval status: success" in output
    assert chunk.text in output
    assert "offline-cli-key" not in output
    assert "offline-cli-key" not in errors
    assert len(transport.requests) == 1
    url, _headers, body, _timeout = transport.requests[0]
    assert url == f"{_BASE_URL}/embeddings"
    assert json.loads(body) == {
        "model": _MODEL,
        "input": ["offline query"],
        "encoding_format": "float",
    }
