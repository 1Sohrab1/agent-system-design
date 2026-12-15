from __future__ import annotations

import pytest
from pydantic import ValidationError

from study_agent.embeddings import EmbeddingConfig

_DEFAULTS = {
    "batch_size": 32,
    "max_batch_chars": 16_000,
    "max_input_chars": 8_000,
    "request_timeout_seconds": 120.0,
    "max_retries": 3,
    "retry_base_seconds": 1.0,
    "retry_max_seconds": 30.0,
}


def test_default_config_uses_documented_conservative_values() -> None:
    config = EmbeddingConfig()

    assert config.model_dump() == _DEFAULTS


def test_config_contains_only_operational_fields() -> None:
    assert set(EmbeddingConfig.model_fields) == set(_DEFAULTS)


@pytest.mark.parametrize(
    "overrides",
    [
        {"model": "test-model"},
        {"dimensions": 1024},
        {"max_retry": 2},
        {"retry_base_second": 1.0},
    ],
)
def test_unknown_or_misspelled_fields_are_rejected(overrides: dict[str, object]) -> None:
    with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
        EmbeddingConfig(**overrides)


def test_json_rejects_unknown_fields() -> None:
    with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
        EmbeddingConfig.model_validate_json('{"batch_size": 8, "unknown": 1}')


def test_config_is_immutable() -> None:
    config = EmbeddingConfig()

    with pytest.raises(ValidationError):
        config.batch_size = 1


def test_config_round_trips_through_json() -> None:
    config = EmbeddingConfig(
        batch_size=8,
        max_batch_chars=4_000,
        max_input_chars=2_000,
        request_timeout_seconds=30.0,
        max_retries=1,
        retry_base_seconds=0.5,
        retry_max_seconds=5.0,
    )

    restored = EmbeddingConfig.model_validate_json(config.model_dump_json())

    assert restored == config


@pytest.mark.parametrize(
    "overrides",
    [
        {"batch_size": 0},
        {"batch_size": -1},
        {"max_batch_chars": 0},
        {"max_batch_chars": -1},
        {"max_input_chars": 0},
        {"max_input_chars": -1},
        {"request_timeout_seconds": 0.0},
        {"request_timeout_seconds": -1.0},
        {"max_retries": -1},
        {"retry_base_seconds": 0.0},
        {"retry_base_seconds": -1.0},
        {"retry_max_seconds": 0.0},
        {"retry_max_seconds": -1.0},
    ],
)
def test_invalid_nonpositive_values_are_rejected(overrides: dict[str, object]) -> None:
    with pytest.raises(ValidationError):
        EmbeddingConfig(**overrides)


@pytest.mark.parametrize(
    "overrides",
    [
        {"batch_size": 129},
        {"max_retries": 6},
        {"request_timeout_seconds": 300.1},
        {"retry_base_seconds": 30.1, "retry_max_seconds": 120.0},
        {"retry_max_seconds": 120.1},
    ],
)
def test_upper_bound_violations_are_rejected(overrides: dict[str, object]) -> None:
    with pytest.raises(ValidationError, match="less than or equal to"):
        EmbeddingConfig(**overrides)


def test_upper_bounds_are_inclusive() -> None:
    config = EmbeddingConfig(
        batch_size=128,
        max_retries=5,
        request_timeout_seconds=300.0,
        retry_base_seconds=30.0,
        retry_max_seconds=120.0,
    )

    assert config.batch_size == 128
    assert config.max_retries == 5
    assert config.request_timeout_seconds == 300.0
    assert config.retry_base_seconds == 30.0
    assert config.retry_max_seconds == 120.0


@pytest.mark.parametrize("value", [float("inf"), float("-inf"), float("nan")])
@pytest.mark.parametrize(
    "field",
    [
        "request_timeout_seconds",
        "retry_base_seconds",
        "retry_max_seconds",
    ],
)
def test_non_finite_durations_are_rejected(field: str, value: float) -> None:
    with pytest.raises(ValidationError):
        EmbeddingConfig(**{field: value})


def test_zero_retries_is_allowed() -> None:
    assert EmbeddingConfig(max_retries=0).max_retries == 0


@pytest.mark.parametrize(
    "overrides",
    [
        {"retry_base_seconds": 0.0},
        {"retry_max_seconds": 0.0},
        {"retry_base_seconds": 2.0, "retry_max_seconds": 1.0},
    ],
)
def test_retry_backoff_remains_valid_when_retries_disabled(
    overrides: dict[str, object],
) -> None:
    with pytest.raises(ValidationError):
        EmbeddingConfig(max_retries=0, **overrides)


def test_input_limit_must_fit_in_batch_limit() -> None:
    with pytest.raises(
        ValidationError,
        match="max_input_chars must be less than or equal to max_batch_chars",
    ):
        EmbeddingConfig(max_batch_chars=1_000, max_input_chars=1_001)


def test_input_and_batch_limits_may_be_equal() -> None:
    config = EmbeddingConfig(max_batch_chars=1_000, max_input_chars=1_000)

    assert config.max_input_chars == config.max_batch_chars


def test_retry_base_must_not_exceed_retry_max() -> None:
    with pytest.raises(
        ValidationError,
        match="retry_base_seconds must be less than or equal to retry_max_seconds",
    ):
        EmbeddingConfig(retry_base_seconds=2.0, retry_max_seconds=1.0)


def test_retry_base_and_max_may_be_equal() -> None:
    config = EmbeddingConfig(retry_base_seconds=5.0, retry_max_seconds=5.0)

    assert config.retry_base_seconds == config.retry_max_seconds
