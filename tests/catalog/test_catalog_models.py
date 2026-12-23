from __future__ import annotations

from decimal import Decimal

import pytest
from pydantic import ValidationError

from study_agent.catalog import (
    ChatModel,
    EmbeddingModel,
    ModelPricing,
    PricingOverride,
    filter_models,
)


def test_pricing_parses_string_and_numeric_components() -> None:
    pricing = ModelPricing.model_validate(
        {"prompt": "0.000005", "completion": 0.000015, "request": 0},
    )

    assert pricing.format_component("prompt") == "0.000005"
    assert pricing.format_component("completion") == "0.000015"
    assert pricing.format_component("missing") == "unavailable"
    assert pricing.status(("prompt", "completion")) == "paid"


@pytest.mark.parametrize(
    ("pricing", "required", "expected"),
    [
        ({"prompt": "0", "completion": "0"}, ("prompt", "completion"), "free"),
        (
            {"prompt": "0", "completion": "0", "request": "0"},
            ("prompt", "completion"),
            "free",
        ),
        ({"prompt": "0", "completion": "0.000001"}, ("prompt", "completion"), "paid"),
        ({"prompt": "0", "completion": "0", "image": "0.001"}, ("prompt", "completion"), "paid"),
        ({"prompt": "0"}, ("prompt", "completion"), "unknown"),
        ({"completion": "0"}, ("prompt", "completion"), "unknown"),
        ({"prompt": "-1", "completion": "0"}, ("prompt", "completion"), "unknown"),
        ({}, ("prompt", "completion"), "unknown"),
        ({"prompt": "0"}, ("prompt",), "free"),
        ({"prompt": "0", "request": "0"}, ("prompt",), "free"),
        ({"prompt": "0", "request": "0.1"}, ("prompt",), "paid"),
    ],
)
def test_free_status_requires_verified_zero_pricing(
    pricing: dict[str, str],
    required: tuple[str, ...],
    expected: str,
) -> None:
    parsed = ModelPricing.model_validate(pricing)

    assert parsed.status(required) == expected


def test_missing_or_empty_pricing_is_never_free() -> None:
    model_without_pricing = ChatModel(id="acme/chat", name="Chat")
    model_with_empty_pricing = ChatModel(
        id="acme/chat",
        name="Chat",
        pricing=ModelPricing.model_validate({}),
    )

    assert model_without_pricing.free_status == "unknown"
    assert not model_without_pricing.is_free
    assert model_with_empty_pricing.free_status == "unknown"
    assert not model_with_empty_pricing.is_free


def test_chat_and_embedding_require_different_pricing_components() -> None:
    zero_prompt_only = ModelPricing.model_validate({"prompt": "0"})
    chat = ChatModel(id="acme/chat", pricing=zero_prompt_only)
    embedding = EmbeddingModel(id="acme/embed", pricing=zero_prompt_only)

    assert chat.free_status == "unknown"
    assert embedding.free_status == "free"
    assert embedding.is_free


@pytest.mark.parametrize(
    "raw_pricing",
    [
        [],
        "free",
        1,
        {"": "0"},
        {"prompt": ""},
        {"prompt": "not-a-number"},
        {"prompt": "nan"},
        {"prompt": "Infinity"},
        {"prompt": True},
        {"prompt": None},
        {"prompt": []},
        {"overrides": "free"},
        {"overrides": None},
        {"overrides": ["not-an-object"]},
        {"overrides": [{"prompt": []}]},
        {"overrides": [{"prompt": True}]},
        {"overrides": [{"prompt": "not-a-number"}]},
        {"overrides": [{"prompt": None}]},
        {"overrides": [{"prompt": "nan"}]},
    ],
)
def test_invalid_pricing_is_rejected(raw_pricing: object) -> None:
    with pytest.raises(ValidationError):
        ModelPricing.model_validate(raw_pricing)


def test_model_metadata_and_provider_derivation() -> None:
    model = ChatModel.model_validate(
        {
            "id": "acme/chat-model",
            "name": "Chat Model",
            "description": "Useful description",
            "context_length": 8192,
            "pricing": {"prompt": "0", "completion": "0"},
            "unknown_future_field": {"ignored": True},
        },
    )

    assert model.provider == "acme"
    assert model.display_name == "Chat Model"
    assert model.context_length == 8192
    assert model.free_status == "free"
    assert model.is_free
    assert model.pricing_summary == "completion=0, prompt=0"


def test_model_without_provider_prefix_or_name_uses_safe_fallbacks() -> None:
    model = ChatModel(id="standalone-model", name="  ")

    assert model.provider == "unknown"
    assert model.name is None
    assert model.display_name == "standalone-model"


@pytest.mark.parametrize(
    "payload",
    [
        {},
        {"id": ""},
        {"id": "acme/chat", "name": 123},
        {"id": " acme/chat"},
        {"id": "acme/ chat"},
        {"id": "acme/chat\n"},
        {"id": "acme/chat", "context_length": -1},
        {"id": "acme/chat", "context_length": "8192"},
        {"id": "acme/chat", "pricing": {"prompt": "free"}},
    ],
)
def test_invalid_model_entries_are_rejected(payload: dict[str, object]) -> None:
    with pytest.raises(ValidationError):
        ChatModel.model_validate(payload)


def test_filter_models_searches_name_provider_and_id() -> None:
    models = (
        ChatModel(
            id="acme/free-chat",
            name="Helpful Free",
            pricing=ModelPricing.model_validate({"prompt": "0", "completion": "0"}),
        ),
        ChatModel(
            id="beta/paid-chat",
            name="Helpful Paid",
            pricing=ModelPricing.model_validate({"prompt": "0.001", "completion": "0.002"}),
        ),
        ChatModel(id="gamma/unknown-chat", name="Mystery"),
    )

    assert [model.id for model in filter_models(models, query="ACME")] == ["acme/free-chat"]
    assert [model.id for model in filter_models(models, query="paid-chat")] == [
        "beta/paid-chat",
    ]
    assert [model.id for model in filter_models(models, query="mystery")] == [
        "gamma/unknown-chat",
    ]
    assert [model.id for model in filter_models(models, free_only=True)] == [
        "acme/free-chat",
    ]
    assert [model.id for model in filter_models(models, query="chat", free_only=True)] == [
        "acme/free-chat",
    ]
    assert filter_models(models, query="no-such-model") == ()


def test_realistic_pricing_with_overrides_array_parses_separately() -> None:
    pricing = ModelPricing.model_validate(
        {
            "prompt": "0",
            "completion": "0",
            "request": "0",
            "image": "0",
            "web_search": "0",
            "internal_reasoning": "0",
            "input_cache_read": "0",
            "input_cache_write": "0",
            "overrides": [
                {
                    "min_prompt_tokens": 200000,
                    "prompt": "0.00001",
                    "completion": "0.00002",
                    "input_cache_read": "0",
                    "input_cache_write": "0",
                },
                {
                    "utc_start": "2026-01-01T00:00:00Z",
                    "utc_end": "2026-01-02T00:00:00Z",
                    "utc_days": "mon-fri",
                    "prompt": "0",
                    "completion": "0",
                },
            ],
        },
    )

    assert pricing.root == {
        "prompt": 0,
        "completion": 0,
        "request": 0,
        "image": 0,
        "web_search": 0,
        "internal_reasoning": 0,
        "input_cache_read": 0,
        "input_cache_write": 0,
    }
    assert len(pricing.overrides) == 2
    override = pricing.overrides[0]
    assert override.min_prompt_tokens == 200000
    assert override.price_items() == (
        ("prompt", Decimal("0.00001")),
        ("completion", Decimal("0.00002")),
        ("input_cache_read", Decimal("0")),
        ("input_cache_write", Decimal("0")),
    )
    assert pricing.overrides[1].utc_start == "2026-01-01T00:00:00Z"
    assert pricing.status(("prompt", "completion")) == "conditional"
    assert "conditional overrides: 2" in pricing.summary()


def test_conditional_pricing_is_never_classified_as_free() -> None:
    pricing = ModelPricing.model_validate(
        {
            "prompt": "0",
            "completion": "0",
            "overrides": [{"min_prompt_tokens": 100000, "prompt": "0.001"}],
        },
    )
    chat = ChatModel(id="acme/conditional-chat", pricing=pricing)

    assert chat.free_status == "conditional"
    assert not chat.is_free
    assert filter_models((chat,), free_only=True) == ()


def test_conditional_overrides_with_only_zero_prices_remain_free() -> None:
    pricing = ModelPricing.model_validate(
        {
            "prompt": "0",
            "completion": "0",
            "overrides": [{"utc_days": "sat,sun", "prompt": "0", "completion": "0"}],
        },
    )
    chat = ChatModel(id="acme/zero-override", pricing=pricing)

    assert chat.free_status == "free"
    assert chat.is_free


def test_override_without_price_fields_is_unknown() -> None:
    pricing = ModelPricing.model_validate(
        {
            "prompt": "0",
            "completion": "0",
            "overrides": [{"min_prompt_tokens": 100}],
        },
    )

    assert pricing.status(("prompt", "completion")) == "unknown"


def test_unknown_pricing_fields_are_preserved_conservatively() -> None:
    pricing = ModelPricing.model_validate(
        {
            "prompt": "0",
            "completion": "0",
            "future_price_component": "0.01",
        },
    )
    chat = ChatModel(id="acme/future-pricing", pricing=pricing)

    assert pricing.unknown_fields == ("future_price_component",)
    assert chat.free_status == "unknown"
    assert not chat.is_free
    assert "unknown fields: future_price_component" in pricing.summary()


def test_unknown_override_fields_are_preserved_conservatively() -> None:
    pricing = ModelPricing.model_validate(
        {
            "prompt": "0",
            "completion": "0",
            "overrides": [{"future_condition": "weekends", "prompt": "0"}],
        },
    )
    chat = ChatModel(id="acme/future-override", pricing=pricing)

    assert pricing.overrides[0].unknown_field_names == ("future_condition",)
    assert chat.free_status == "unknown"
    assert not chat.is_free


def test_request_and_reasoning_charges_prevent_free_classification() -> None:
    request_priced = ChatModel.model_validate(
        {
            "id": "acme/request-chat",
            "pricing": {"prompt": "0", "completion": "0", "request": "0.001"},
        },
    )
    reasoning_priced = ChatModel.model_validate(
        {
            "id": "acme/reasoning-chat",
            "pricing": {
                "prompt": "0",
                "completion": "0",
                "internal_reasoning": "0.0001",
            },
        },
    )

    assert request_priced.free_status == "paid"
    assert reasoning_priced.free_status == "paid"
    assert not request_priced.is_free
    assert not reasoning_priced.is_free


def test_explicit_free_variant_is_recognized_but_pricing_still_governs_status() -> None:
    free_variant = ChatModel.model_validate(
        {
            "id": "acme/chat:free",
            "pricing": {
                "prompt": "0",
                "completion": "0",
                "request": "0",
            },
        },
    )
    free_variant_missing_pricing = ChatModel(id="acme/other:free")
    free_variant_mispriced = ChatModel.model_validate(
        {
            "id": "acme/mispriced:free",
            "pricing": {"prompt": "0.001", "completion": "0"},
        },
    )

    assert free_variant.is_free_variant
    assert free_variant.is_free
    assert free_variant_missing_pricing.is_free_variant
    assert free_variant_missing_pricing.free_status == "unknown"
    assert not free_variant_missing_pricing.is_free
    assert free_variant_mispriced.is_free_variant
    assert free_variant_mispriced.free_status == "paid"
    assert not free_variant_mispriced.is_free


def test_embedding_pricing_with_overrides_is_validated() -> None:
    model = EmbeddingModel.model_validate(
        {
            "id": "acme/embed",
            "pricing": {
                "prompt": "0",
                "overrides": [
                    {
                        "min_prompt_tokens": 1000,
                        "prompt": "0.00001",
                    },
                ],
            },
        },
    )

    assert model.free_status == "conditional"
    assert not model.is_free
    assert model.pricing is not None
    assert model.pricing.format_component("prompt") == "0"


def test_pricing_override_fixture_does_not_coerce_invalid_values() -> None:
    with pytest.raises(ValidationError, match="pricing override at index 0"):
        ModelPricing.model_validate(
            {
                "prompt": "0",
                "completion": "0",
                "overrides": [{"prompt": {"nested": "0"}}],
            },
        )
    assert PricingOverride.model_validate({"prompt": "0"}).prompt == 0
