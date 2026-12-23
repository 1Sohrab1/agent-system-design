from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass, field

import pytest
from pydantic import SecretStr

from study_agent.config import Settings
from study_agent.embeddings import (
    EmbeddingBatch,
    EmbeddingConfig,
    EmbeddingHttpResponse,
    EmbeddingProviderError,
    EmbeddingVector,
    OpenRouterEmbeddingProvider,
)
from study_agent.retrieval import (
    QueryEmbedding,
    RetrievalConfigurationError,
    RetrievalQueryError,
    embed_query,
)

_MODEL = "synthetic/embedding-model:free"
_RETURNED_MODEL = "synthetic/returned-model:free"
_PROVIDER = "fake-provider"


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


def _batch(
    vector: Sequence[float] = (0.5, 0.25),
    *,
    model: str = _MODEL,
    count: int = 1,
) -> EmbeddingBatch:
    vectors = tuple(EmbeddingVector(tuple(vector)) for _ in range(count))
    return EmbeddingBatch(
        returned_model=model,
        dimensions=len(vector),
        vectors=vectors,
        indexes=tuple(range(count)),
    )


def test_embed_query_sends_only_user_query_to_injected_provider() -> None:
    provider = FakeProvider(responses=[_batch((0.25, 0.75))])

    result = embed_query(
        "What is a flip-flop?",
        provider,
        expected_provider=_PROVIDER,
        expected_model=_MODEL,
        expected_returned_model=_MODEL,
        expected_dimensions=2,
    )

    assert isinstance(result, QueryEmbedding)
    assert provider.calls == [("What is a flip-flop?",)]
    assert result.query == "What is a flip-flop?"
    assert result.vector == EmbeddingVector((0.25, 0.75))
    assert result.provider == _PROVIDER
    assert result.model_id == _MODEL
    assert result.returned_model == _MODEL
    assert result.dimensions == 2


def test_embed_query_preserves_distinct_requested_and_returned_models() -> None:
    provider = FakeProvider(responses=[_batch(model=_RETURNED_MODEL)])

    result = embed_query(
        "Alias query",
        provider,
        expected_provider=_PROVIDER,
        expected_model=_MODEL,
        expected_returned_model=_RETURNED_MODEL,
    )

    assert result.provider == _PROVIDER
    assert result.model_id == _MODEL
    assert result.returned_model == _RETURNED_MODEL


@pytest.mark.parametrize(
    "query",
    [
        pytest.param("", id="empty"),
        pytest.param("   \n\t", id="whitespace"),
        pytest.param(None, id="none"),
        pytest.param(123, id="integer"),
    ],
)
def test_embed_query_rejects_invalid_query_without_provider_call(query: object) -> None:
    provider = FakeProvider()

    with pytest.raises(RetrievalQueryError):
        embed_query(query, provider)  # type: ignore[arg-type]

    assert provider.calls == []


def test_embed_query_enforces_configured_input_length_without_provider_call() -> None:
    provider = FakeProvider()
    config = EmbeddingConfig(max_input_chars=4, max_batch_chars=4)

    with pytest.raises(RetrievalQueryError, match="max_input_chars"):
        embed_query("12345", provider, config=config)

    assert provider.calls == []


def test_embed_query_rejects_invalid_provider_or_configuration_without_call() -> None:
    with pytest.raises(RetrievalConfigurationError):
        embed_query("query", object())  # type: ignore[arg-type]

    provider = FakeProvider()
    with pytest.raises(RetrievalConfigurationError):
        embed_query("query", provider, config=object())  # type: ignore[arg-type]

    assert provider.calls == []


def test_embed_query_rejects_provider_metadata_mismatch_before_request() -> None:
    provider = FakeProvider()

    with pytest.raises(RetrievalQueryError, match="provider does not match"):
        embed_query("query", provider, expected_provider="other-provider")
    assert provider.calls == []

    with pytest.raises(RetrievalQueryError, match="model does not match"):
        embed_query("query", provider, expected_model="other/model")
    assert provider.calls == []


@pytest.mark.parametrize(
    ("provider_name", "model_id", "match"),
    [
        pytest.param(" ", _MODEL, "provider name", id="provider-blank"),
        pytest.param(" padded ", _MODEL, "surrounding whitespace", id="provider-padded"),
        pytest.param(_PROVIDER, "", "model ID", id="model-empty"),
        pytest.param(_PROVIDER, 123, "model ID", id="model-non-string"),
    ],
)
def test_embed_query_rejects_invalid_provider_metadata(
    provider_name: object,
    model_id: object,
    match: str,
) -> None:
    provider = FakeProvider()
    provider.provider_name = provider_name  # type: ignore[assignment]
    provider.model_id = model_id  # type: ignore[assignment]

    with pytest.raises(RetrievalConfigurationError, match=match):
        embed_query("query", provider)
    assert provider.calls == []


@pytest.mark.parametrize(
    ("response", "match"),
    [
        pytest.param(object(), "invalid embedding batch", id="wrong-type"),
        pytest.param(_batch(count=2), "exactly one vector", id="too-many-vectors"),
        pytest.param(_batch((0.1, 0.2, 0.3), count=1), "dimensions", id="dimensions"),
        pytest.param(_batch(model="other/model"), "returned model", id="returned-model"),
    ],
)
def test_embed_query_rejects_invalid_or_incompatible_provider_response(
    response: object,
    match: str,
) -> None:
    provider = FakeProvider(responses=[response])

    with pytest.raises(RetrievalQueryError, match=match):
        embed_query(
            "query",
            provider,
            expected_returned_model=_MODEL,
            expected_dimensions=2,
        )

    assert provider.calls == [("query",)]


def test_embed_query_propagates_provider_failure_without_hidden_retry() -> None:
    failure = EmbeddingProviderError("synthetic failure", status_code=503)
    provider = FakeProvider(responses=[failure])

    with pytest.raises(EmbeddingProviderError):
        embed_query("query", provider)

    assert provider.calls == [("query",)]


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


def test_embed_query_reuses_openrouter_provider_with_fake_transport() -> None:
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
    provider = OpenRouterEmbeddingProvider(
        settings=Settings(
            _env_file=None,
            openrouter_api_key=SecretStr("offline-test-key"),
            openrouter_base_url="https://offline.test/api/v1",
        ),
        model_id=_MODEL,
        transport=transport,
        sleep_fn=lambda _: None,
    )

    result = embed_query(
        "only this user query",
        provider,
        expected_provider="openrouter",
        expected_model=_MODEL,
        expected_returned_model=_MODEL,
        expected_dimensions=2,
    )

    assert result.vector == EmbeddingVector((0.9, 0.8))
    assert result.provider == "openrouter"
    assert result.model_id == _MODEL
    assert len(transport.requests) == 1
    url, headers, body, _timeout = transport.requests[0]
    assert url == "https://offline.test/api/v1/embeddings"
    assert headers["Authorization"] == "Bearer offline-test-key"
    assert json.loads(body)["input"] == ["only this user query"]
