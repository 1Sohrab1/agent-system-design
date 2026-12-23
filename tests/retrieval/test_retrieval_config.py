from __future__ import annotations

import math

import pytest
from pydantic import ValidationError

from study_agent.retrieval import RetrievalConfig, RetrievalStrategy


def test_retrieval_config_defaults_and_immutability() -> None:
    config = RetrievalConfig()

    assert config.strategy is RetrievalStrategy.COSINE
    assert config.top_k == 5
    assert config.minimum_similarity == 0.0
    assert config.max_evidence_count == 20
    with pytest.raises(ValidationError):
        config.top_k = 3  # type: ignore[misc]


def test_retrieval_config_accepts_valid_bounds() -> None:
    config = RetrievalConfig(
        strategy="cosine",
        top_k=1,
        minimum_similarity=-1,
        max_evidence_count=1,
    )
    upper = RetrievalConfig(
        top_k=50,
        minimum_similarity=1.0,
        max_evidence_count=50,
    )

    assert config.top_k == 1
    assert config.minimum_similarity == -1.0
    assert upper.minimum_similarity == 1.0


@pytest.mark.parametrize(
    ("update", "match"),
    [
        pytest.param({"strategy": "dot"}, "Input should be 'cosine'", id="strategy"),
        pytest.param({"top_k": 0}, "greater than or equal to 1", id="top-k-low"),
        pytest.param({"top_k": 51}, "less than or equal to 50", id="top-k-high"),
        pytest.param({"top_k": True}, "valid integer", id="top-k-bool"),
        pytest.param({"top_k": 2.0}, "valid integer", id="top-k-float"),
        pytest.param({"max_evidence_count": 0}, "greater than or equal to 1", id="max-low"),
        pytest.param({"max_evidence_count": 101}, "less than or equal to 100", id="max-high"),
        pytest.param({"max_evidence_count": True}, "valid integer", id="max-bool"),
        pytest.param(
            {"minimum_similarity": True},
            "minimum_similarity must be a finite number",
            id="similarity-bool",
        ),
        pytest.param(
            {"minimum_similarity": "0.5"},
            "minimum_similarity must be a finite number",
            id="similarity-string",
        ),
        pytest.param(
            {"minimum_similarity": math.nan},
            "minimum_similarity must be finite",
            id="similarity-nan",
        ),
        pytest.param(
            {"minimum_similarity": math.inf},
            "minimum_similarity must be finite",
            id="similarity-inf",
        ),
        pytest.param(
            {"minimum_similarity": -math.inf},
            "minimum_similarity must be finite",
            id="similarity-negative-inf",
        ),
        pytest.param(
            {"minimum_similarity": 1.01},
            "less than or equal to 1",
            id="similarity-high",
        ),
        pytest.param(
            {"minimum_similarity": -1.01},
            "greater than or equal to -1",
            id="similarity-low",
        ),
        pytest.param(
            {"top_k": 10, "max_evidence_count": 5},
            "top_k must be less than or equal to max_evidence_count",
            id="top-k-exceeds-max",
        ),
    ],
)
def test_retrieval_config_rejects_invalid_values(
    update: dict[str, object],
    match: str,
) -> None:
    with pytest.raises(ValidationError, match=match):
        RetrievalConfig(**update)  # type: ignore[arg-type]


def test_retrieval_config_rejects_extra_fields() -> None:
    with pytest.raises(ValidationError, match="extra_forbidden"):
        RetrievalConfig(api_key="must-not-exist")  # type: ignore[call-arg]
