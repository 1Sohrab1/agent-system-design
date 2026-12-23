from __future__ import annotations

import hashlib
import re

import pytest

from study_agent.chunking import Chunk, ChunkContentKind, ChunkSourcePage
from study_agent.embeddings import (
    EmbeddingConfig,
    EmbeddingConfigurationError,
    EmbeddingInputError,
    compute_input_sha256,
    plan_embedding_batches,
)


def _source_page() -> ChunkSourcePage:
    return ChunkSourcePage(
        page_number=1,
        source_raw_sha256="a" * 64,
        line_start=1,
        line_end=1,
        char_start=0,
        char_end=1,
        extraction_warnings=(),
        cleaning_warnings=(),
    )


def _chunk(text: str, *, index: int = 0) -> Chunk:
    return Chunk(
        chunk_id=f"{index + 1:064x}",
        chunk_index=index,
        chunking_version="1",
        source_filename="book.pdf",
        page_start=1,
        page_end=1,
        text=text,
        char_count=len(text),
        content_kind=ChunkContentKind.PROSE,
        heading_path=(),
        overlap_chars=0,
        source_pages=(_source_page(),),
    )


def _config(**overrides: int) -> EmbeddingConfig:
    defaults: dict[str, int] = {
        "batch_size": 10,
        "max_input_chars": 100,
        "max_batch_chars": 100,
        "max_retries": 0,
    }
    defaults.update(overrides)
    return EmbeddingConfig(**defaults)


def test_compute_input_sha256_matches_known_vectors() -> None:
    assert (
        compute_input_sha256("")
        == "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
    )
    assert (
        compute_input_sha256("abc")
        == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    )


def test_compute_input_sha256_hashes_utf8_without_normalizing() -> None:
    assert (
        compute_input_sha256("سلام")
        == "bda1fa48345336618741fd2c4bc02809eb099c49a9b02fb5056401ab6d4dc3e6"
    )
    assert (
        compute_input_sha256("متن فارسی ۱۲۳")
        == "e466adbe5fd4107b4dd0e9a27174c322e7935c5173a3996a5618492e9db11f42"
    )
    assert compute_input_sha256("سلام") == hashlib.sha256("سلام".encode()).hexdigest()


def test_compute_input_sha256_preserves_exact_text() -> None:
    assert (
        compute_input_sha256("  hello  ")
        == "344104d101f749841284439fff5c0bba31d272f7f7606b63bbb36694e71d02fe"
    )
    assert compute_input_sha256("  hello  ") != compute_input_sha256("hello")
    assert compute_input_sha256("Hello") != compute_input_sha256("hello")


def test_compute_input_sha256_returns_lowercase_64_hex_digest() -> None:
    digest = compute_input_sha256("test digest")

    assert re.fullmatch(r"[0-9a-f]{64}", digest) is not None


def test_compute_input_sha256_rejects_non_string() -> None:
    with pytest.raises(EmbeddingInputError, match="must be a string"):
        compute_input_sha256(123)  # type: ignore[arg-type]


def test_compute_input_sha256_rejects_unpaired_surrogate() -> None:
    with pytest.raises(EmbeddingInputError, match="cannot be encoded as UTF-8") as error:
        compute_input_sha256("prefix-\ud800-suffix")

    assert isinstance(error.value.__cause__, UnicodeEncodeError)


def test_compute_input_sha256_surrogate_error_does_not_expose_input() -> None:
    text = "private-surrogate-\ud800-value"

    with pytest.raises(EmbeddingInputError) as error:
        compute_input_sha256(text)

    message = str(error.value)
    assert "private-surrogate" not in message
    assert "value" not in message
    assert text not in message


@pytest.mark.parametrize("chunks", [(), []])
def test_plan_embedding_batches_rejects_empty_input(
    chunks: tuple[Chunk, ...] | list[Chunk],
) -> None:
    with pytest.raises(EmbeddingInputError, match="at least one chunk"):
        plan_embedding_batches(chunks, config=_config())


def test_plan_embedding_batches_rejects_non_sequence_input() -> None:
    with pytest.raises(EmbeddingInputError, match="sequence of Chunk objects"):
        plan_embedding_batches("not-a-sequence", config=_config())  # type: ignore[arg-type]
    with pytest.raises(EmbeddingInputError, match="sequence of Chunk objects"):
        plan_embedding_batches(b"not-a-sequence", config=_config())  # type: ignore[arg-type]


def test_plan_embedding_batches_rejects_non_chunk_items() -> None:
    with pytest.raises(EmbeddingInputError, match="must be a Chunk"):
        plan_embedding_batches([object()], config=_config())  # type: ignore[list-item]


def test_plan_embedding_batches_rejects_invalid_config_instance() -> None:
    with pytest.raises(EmbeddingConfigurationError, match="EmbeddingConfig"):
        plan_embedding_batches(
            [_chunk("text")],
            config="not-config",  # type: ignore[arg-type]
        )


def test_plan_embedding_batches_rejects_whitespace_only_chunk() -> None:
    with pytest.raises(EmbeddingInputError, match="whitespace-only"):
        plan_embedding_batches([_chunk("   \t\n ")], config=_config())


def test_plan_embedding_batches_single_chunk() -> None:
    chunk = _chunk("single chunk")

    batches = plan_embedding_batches([chunk], config=_config())

    assert batches == ((chunk,),)
    assert batches[0][0] is chunk


def test_plan_embedding_batches_uses_defaults() -> None:
    first = _chunk("first", index=0)
    second = _chunk("second", index=1)

    batches = plan_embedding_batches([first, second])

    assert batches == ((first, second),)


def test_plan_embedding_batches_multiple_batches_preserve_order() -> None:
    texts = ["a", "bb", "ccc", "dddd", "eeeee"]
    chunks = [_chunk(text, index=index) for index, text in enumerate(texts)]
    config = _config(batch_size=2)

    batches = plan_embedding_batches(chunks, config=config)

    assert [len(batch) for batch in batches] == [2, 2, 1]
    assert [chunk.chunk_index for batch in batches for chunk in batch] == [0, 1, 2, 3, 4]
    assert [chunk for batch in batches for chunk in batch] == chunks


def test_plan_embedding_batches_respects_batch_size_boundary() -> None:
    chunks = [_chunk(f"chunk-{index}", index=index) for index in range(3)]
    config = _config(batch_size=2, max_batch_chars=1000)

    batches = plan_embedding_batches(chunks, config=config)

    assert [len(batch) for batch in batches] == [2, 1]
    assert plan_embedding_batches(chunks[:2], config=config) == (tuple(chunks[:2]),)


def test_plan_embedding_batches_allows_exact_per_input_character_limit() -> None:
    chunks = [_chunk(text, index=index) for index, text in enumerate(["abc", "def", "ghi"])]
    config = _config(max_input_chars=3, max_batch_chars=9)

    batches = plan_embedding_batches(chunks, config=config)

    assert batches == (tuple(chunks),)


def test_plan_embedding_batches_rejects_chunk_over_per_input_limit_without_leaking_text() -> None:
    secret = "secret-chunk-content-that-must-not-leak"
    chunks = [_chunk("ok", index=0), _chunk(secret, index=1)]
    config = _config(max_input_chars=5, max_batch_chars=100)

    with pytest.raises(
        EmbeddingInputError,
        match=r"position 1.*max_input_chars \(5\)",
    ) as error:
        plan_embedding_batches(chunks, config=config)

    assert secret not in str(error.value)
    assert error.value.path.name == "<embedding-batches>"


def test_plan_embedding_batches_rejects_chunk_over_batch_limit() -> None:
    config = EmbeddingConfig.model_construct(
        batch_size=1,
        max_input_chars=10,
        max_batch_chars=3,
        request_timeout_seconds=120.0,
        max_retries=0,
        retry_base_seconds=1.0,
        retry_max_seconds=30.0,
    )

    with pytest.raises(EmbeddingInputError, match=r"max_batch_chars \(3\)"):
        plan_embedding_batches([_chunk("abcd")], config=config)


def test_plan_embedding_batches_respects_total_batch_character_boundary() -> None:
    chunks = [_chunk(text, index=index) for index, text in enumerate(["abc", "de", "fg"])]
    config = _config(batch_size=10, max_input_chars=3, max_batch_chars=6)

    batches = plan_embedding_batches(chunks, config=config)

    assert batches == ((chunks[0], chunks[1]), (chunks[2],))

    exact = [_chunk("abc", index=0), _chunk("def", index=1)]
    assert plan_embedding_batches(exact, config=config) == (tuple(exact),)


def test_plan_embedding_batches_counts_unicode_code_points_not_bytes() -> None:
    chunks = [_chunk("سلام", index=index) for index in range(3)]
    config = _config(batch_size=10, max_input_chars=4, max_batch_chars=8)

    batches = plan_embedding_batches(chunks, config=config)

    assert batches == ((chunks[0], chunks[1]), (chunks[2],))


def test_plan_embedding_batches_is_deterministic_and_does_not_mutate_input() -> None:
    chunks = [_chunk(text, index=index) for index, text in enumerate(["one", "two", "three"])]
    original_texts = [chunk.text for chunk in chunks]
    original_dump = [chunk.model_dump_json() for chunk in chunks]
    config = _config(batch_size=2)

    first = plan_embedding_batches(chunks, config=config)
    second = plan_embedding_batches(chunks, config=config)

    assert first == second
    assert [chunk.text for chunk in chunks] == original_texts
    assert [chunk.model_dump_json() for chunk in chunks] == original_dump
    expected = [_chunk(text, index=index) for index, text in enumerate(["one", "two", "three"])]
    assert chunks == expected
    for batch, original_batch in zip(first, second, strict=True):
        for planned, original in zip(batch, original_batch, strict=True):
            assert planned is original
