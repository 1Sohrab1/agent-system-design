from __future__ import annotations

from pathlib import Path

import pytest

from study_agent.embeddings import (
    EmbeddingConfigurationError,
    EmbeddingError,
    EmbeddingInputError,
    EmbeddingPersistenceError,
    EmbeddingProviderError,
    EmbeddingResponseError,
    EmbeddingsOutputExistsError,
    EmbeddingsOutputPathError,
)


@pytest.mark.parametrize(
    "error_type",
    [
        EmbeddingInputError,
        EmbeddingConfigurationError,
        EmbeddingPersistenceError,
        EmbeddingProviderError,
        EmbeddingResponseError,
        EmbeddingsOutputExistsError,
        EmbeddingsOutputPathError,
    ],
)
def test_all_errors_inherit_from_embedding_error(error_type: type[Exception]) -> None:
    assert issubclass(error_type, EmbeddingError)


def test_input_error_exposes_path_and_detail(tmp_path: Path) -> None:
    path = tmp_path / "chunks.jsonl"
    error = EmbeddingInputError(path, "no chunk records")

    assert error.path == path
    assert error.detail == "no chunk records"
    assert str(path) in str(error)
    assert "no chunk records" in str(error)


def test_configuration_error_is_safe_and_descriptive() -> None:
    error = EmbeddingConfigurationError("OPENROUTER_API_KEY is not configured")

    assert "OPENROUTER_API_KEY" in str(error)
    assert "Invalid embedding configuration" in str(error)


def test_provider_error_keeps_optional_typed_fields() -> None:
    error = EmbeddingProviderError(
        "rate limited",
        status_code=429,
        provider_code="rate_limit",
    )

    assert error.detail == "rate limited"
    assert error.status_code == 429
    assert error.provider_code == "rate_limit"
    assert "HTTP 429" in str(error)
    assert "rate_limit" in str(error)


def test_provider_error_allows_missing_optional_fields() -> None:
    error = EmbeddingProviderError("connection failed")

    assert error.status_code is None
    assert error.provider_code is None
    assert "connection failed" in str(error)


def test_provider_error_accepts_integer_provider_code() -> None:
    error = EmbeddingProviderError("bad request", status_code=400, provider_code=1001)

    assert error.provider_code == 1001
    assert "1001" in str(error)


def test_response_error_is_descriptive() -> None:
    error = EmbeddingResponseError("missing embedding for index 2")

    assert error.detail == "missing embedding for index 2"
    assert "missing embedding for index 2" in str(error)


def test_persistence_error_exposes_path_and_detail(tmp_path: Path) -> None:
    path = tmp_path / "book.embeddings.jsonl.partial"
    error = EmbeddingPersistenceError(path, "line 1 is not a valid embedding record")

    assert error.path == path
    assert error.detail == "line 1 is not a valid embedding record"
    assert str(path) in str(error)
    assert "line 1 is not a valid embedding record" in str(error)


def test_output_exists_error_exposes_path(tmp_path: Path) -> None:
    path = tmp_path / "book.embeddings.jsonl"
    error = EmbeddingsOutputExistsError(path)

    assert error.path == path
    assert str(path) in str(error)


def test_output_path_error_exposes_both_paths(tmp_path: Path) -> None:
    path = tmp_path / "outside.embeddings.jsonl"
    output_dir = tmp_path / "indexes"
    error = EmbeddingsOutputPathError(path, output_dir)

    assert error.path == path
    assert error.output_dir == output_dir
    assert str(path) in str(error)
    assert str(output_dir) in str(error)


def test_error_messages_do_not_contain_authorization_material() -> None:
    error = EmbeddingProviderError(
        "unauthorized",
        status_code=401,
        provider_code="invalid_api_key",
    )

    message = str(error)
    assert "Bearer" not in message
    assert "Authorization" not in message
    assert "api_key=" not in message
    assert not hasattr(error, "api_key")
    assert not hasattr(error, "headers")
