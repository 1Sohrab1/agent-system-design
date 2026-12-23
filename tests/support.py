"""Synthetic offline fixtures shared by answer-layer root tests."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

from pydantic import SecretStr

from study_agent.chat import ChatMessage, ChatResponse
from study_agent.chunking import Chunk, ChunkContentKind, ChunkSourcePage
from study_agent.chunking.splitter import CHUNKING_VERSION, make_chunk_id
from study_agent.config import Settings
from study_agent.embeddings import (
    EmbeddingBatch,
    EmbeddingHttpResponse,
    EmbeddingRecord,
    EmbeddingVector,
    build_embedding_manifest,
    compute_input_file_sha256,
    compute_input_sha256,
    manifest_path_for,
    write_embedding_manifest,
)
from study_agent.retrieval import RetrievedEvidence

MODEL = "synthetic/embedding-model:free"
PROVIDER = "fake-provider"
BASE_URL = "https://offline.test/api/v1"


@dataclass(frozen=True)
class IndexFixture:
    chunks_path: Path
    index_path: Path
    manifest_path: Path
    chunks: tuple[Chunk, ...]
    records: tuple[EmbeddingRecord, ...]


@dataclass
class FakeEmbeddingProvider:
    responses: list[object] = field(default_factory=list)
    model_id: str = MODEL
    provider_name: str = PROVIDER
    calls: list[tuple[str, ...]] = field(default_factory=list)

    def embed(self, texts: Sequence[str]) -> EmbeddingBatch:
        self.calls.append(tuple(texts))
        if not self.responses:
            raise AssertionError("unexpected embedding provider request")
        outcome = self.responses.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        assert isinstance(outcome, EmbeddingBatch)
        return outcome


@dataclass
class FakeChatProvider:
    responses: list[object] = field(default_factory=list)
    calls: list[tuple[ChatMessage, ...]] = field(default_factory=list)

    def complete(self, messages: Sequence[ChatMessage]) -> ChatResponse:
        self.calls.append(tuple(messages))
        if not self.responses:
            raise AssertionError("unexpected chat provider request")
        outcome = self.responses.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        assert isinstance(outcome, ChatResponse)
        return outcome


@dataclass
class FakePostTransport:
    outcomes: list[object] = field(default_factory=list)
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
        assert isinstance(outcome, EmbeddingHttpResponse)
        return outcome


def settings(*, api_key: SecretStr | None = None) -> Settings:
    return Settings(
        _env_file=None,
        openrouter_api_key=api_key,
        openrouter_base_url=BASE_URL,
    )


def source_pages(page_start: int, page_end: int) -> tuple[ChunkSourcePage, ...]:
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


def make_chunk(
    text: str,
    *,
    index: int = 0,
    source_filename: str = "book.pdf",
    page_start: int = 1,
    page_end: int = 1,
    heading_path: tuple[str, ...] = (),
    content_kind: ChunkContentKind = ChunkContentKind.PROSE,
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
        content_kind=content_kind,
        heading_path=heading_path,
        overlap_chars=0,
        source_pages=source_pages(page_start, page_end),
    )


def record_for_chunk(
    chunk: Chunk,
    vector: tuple[float, ...],
    *,
    provider: str = PROVIDER,
) -> EmbeddingRecord:
    return EmbeddingRecord(
        embedding_version="1",
        provider=provider,
        requested_model=MODEL,
        returned_model=MODEL,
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


def make_index(
    base_dir: Path,
    chunks: tuple[Chunk, ...],
    vectors: tuple[tuple[float, ...], ...],
    *,
    provider: str = PROVIDER,
) -> IndexFixture:
    base_dir.mkdir(parents=True, exist_ok=True)
    chunks_path = base_dir / "book.chunks.jsonl"
    chunks_path.write_text(
        "\n".join(chunk.model_dump_json() for chunk in chunks) + "\n",
        encoding="utf-8",
    )
    records = tuple(
        record_for_chunk(chunk, vector, provider=provider)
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


def retrieved_evidence(chunk: Chunk, *, score: float = 0.9) -> RetrievedEvidence:
    return RetrievedEvidence(
        chunk_id=chunk.chunk_id,
        score=score,
        chunk_index=chunk.chunk_index,
        source_filename=chunk.source_filename,
        page_start=chunk.page_start,
        page_end=chunk.page_end,
        content_kind=chunk.content_kind,
        heading_path=chunk.heading_path,
        overlap_chars=chunk.overlap_chars,
        char_count=chunk.char_count,
        text=chunk.text,
    )


def embedding_batch(vector: Sequence[float], *, model: str = MODEL) -> EmbeddingBatch:
    return EmbeddingBatch(
        returned_model=model,
        dimensions=len(vector),
        vectors=(EmbeddingVector(tuple(vector)),),
        indexes=(0,),
    )


def chat_response(
    content: str = "پاسخ آزمون [E1]",
    *,
    model: str = MODEL,
    finish_reason: str | None = "stop",
) -> ChatResponse:
    return ChatResponse(
        returned_model=model,
        content=content,
        finish_reason=finish_reason,
    )
