"""Immutable typed models for OpenRouter chat and embedding catalogs.

Only catalog fields consumed by the application are strictly modeled. Unknown
response fields are ignored at the model level, and unknown pricing fields are
preserved as names that make free classification conservative. Base pricing is
represented separately from conditional pricing ``overrides`` arrays (which
are never parsed as numeric prices). Missing pricing is never treated as free.
"""

from __future__ import annotations

from collections.abc import Sequence
from decimal import Decimal, InvalidOperation
from typing import ClassVar, Literal, TypeVar

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    JsonValue,
    StrictInt,
    StrictStr,
    ValidationError,
    ValidationInfo,
    field_validator,
    model_validator,
)

FreeStatus = Literal["free", "paid", "conditional", "unknown"]

_PRICE_FIELDS: tuple[str, ...] = (
    "prompt",
    "completion",
    "request",
    "image",
    "web_search",
    "internal_reasoning",
    "input_cache_read",
    "input_cache_write",
)
_BASE_PRICE_FIELDS = frozenset(_PRICE_FIELDS)
_CONDITION_FIELDS: tuple[str, ...] = (
    "min_prompt_tokens",
    "utc_start",
    "utc_end",
    "utc_days",
)


def _parse_decimal_price(component: str, value: object) -> Decimal:
    """Parse one decimal price value without coercing arbitrary objects."""

    if isinstance(value, bool):
        raise ValueError(f"pricing component '{component}' must be a decimal number")
    if isinstance(value, str):
        text = value.strip()
        if not text:
            raise ValueError(f"pricing component '{component}' must not be empty")
        try:
            price = Decimal(text)
        except InvalidOperation as exc:
            raise ValueError(
                f"pricing component '{component}' is not a valid decimal",
            ) from exc
    elif isinstance(value, (int, float, Decimal)):
        try:
            price = Decimal(str(value))
        except InvalidOperation as exc:
            raise ValueError(
                f"pricing component '{component}' is not a valid decimal",
            ) from exc
    else:
        raise ValueError(f"pricing component '{component}' must be a decimal number")

    if not price.is_finite():
        raise ValueError(f"pricing component '{component}' must be finite")
    return price


def _first_validation_detail(exc: ValidationError) -> str:
    errors = exc.errors()
    if not errors:
        return "validation failed"
    first = errors[0]
    location = ".".join(str(part) for part in first.get("loc", ()))
    message = str(first.get("msg", "validation failed"))
    return f"{location}: {message}" if location else message


class PricingOverride(BaseModel):
    """One conditional pricing override object from ``pricing.overrides``.

    Known condition metadata is preserved without numeric coercion. Overridden
    price fields are parsed as strict finite decimals. Unknown fields are
    retained by Pydantic and make free classification conservative.
    """

    model_config = ConfigDict(frozen=True, extra="allow")

    min_prompt_tokens: JsonValue | None = None
    utc_start: JsonValue | None = None
    utc_end: JsonValue | None = None
    utc_days: JsonValue | None = None

    prompt: Decimal | None = None
    completion: Decimal | None = None
    request: Decimal | None = None
    image: Decimal | None = None
    web_search: Decimal | None = None
    internal_reasoning: Decimal | None = None
    input_cache_read: Decimal | None = None
    input_cache_write: Decimal | None = None

    @field_validator(*_PRICE_FIELDS, mode="before")
    @classmethod
    def _parse_override_prices(cls, value: object, info: ValidationInfo) -> Decimal:
        field_name = info.field_name or "override"
        return _parse_decimal_price(field_name, value)

    @property
    def unknown_field_names(self) -> tuple[str, ...]:
        extras = self.model_extra
        return tuple(sorted(extras)) if extras else ()

    def price_items(self) -> tuple[tuple[str, Decimal], ...]:
        """Return overridden price fields in deterministic field order."""

        items: list[tuple[str, Decimal]] = []
        candidates = (
            ("prompt", self.prompt),
            ("completion", self.completion),
            ("request", self.request),
            ("image", self.image),
            ("web_search", self.web_search),
            ("internal_reasoning", self.internal_reasoning),
            ("input_cache_read", self.input_cache_read),
            ("input_cache_write", self.input_cache_write),
        )
        for name, value in candidates:
            if value is not None:
                items.append((name, value))
        return tuple(items)


class ModelPricing(BaseModel):
    """Separate base price components and conditional pricing overrides.

    The OpenRouter API returns ``pricing`` as an object containing decimal
    price strings and, optionally, an ``overrides`` array of conditional
    pricing objects. ``overrides`` is validated as a list of objects and is
    never parsed as a numeric component.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    base: tuple[tuple[str, Decimal], ...] = ()
    overrides: tuple[PricingOverride, ...] = ()
    unknown_fields: tuple[str, ...] = ()

    @model_validator(mode="before")
    @classmethod
    def _parse_api_pricing(cls, value: object) -> object:
        if isinstance(value, ModelPricing):
            return value
        if not isinstance(value, dict):
            raise ValueError("pricing must be an object")

        base: list[tuple[str, Decimal]] = []
        overrides: list[PricingOverride] = []
        unknown_fields: list[str] = []

        for raw_name, raw_value in value.items():
            if not isinstance(raw_name, str) or not raw_name:
                raise ValueError("pricing component names must be non-empty strings")

            if raw_name == "overrides":
                if not isinstance(raw_value, list):
                    raise ValueError("pricing 'overrides' must be a list of objects")
                parsed_overrides: list[PricingOverride] = []
                for index, raw_override in enumerate(raw_value):
                    if not isinstance(raw_override, dict):
                        raise ValueError(
                            f"pricing override at index {index} must be an object",
                        )
                    try:
                        parsed_overrides.append(PricingOverride.model_validate(raw_override))
                    except ValidationError as exc:
                        raise ValueError(
                            f"pricing override at index {index} is invalid: "
                            f"{_first_validation_detail(exc)}",
                        ) from exc
                overrides.extend(parsed_overrides)
                continue

            if raw_name in _BASE_PRICE_FIELDS:
                base.append((raw_name, _parse_decimal_price(raw_name, raw_value)))
                continue

            # Preserve forward compatibility without assuming an unknown
            # field is a harmless price component.
            unknown_fields.append(raw_name)

        return {
            "base": tuple(base),
            "overrides": tuple(overrides),
            "unknown_fields": tuple(sorted(set(unknown_fields))),
        }

    @property
    def root(self) -> dict[str, Decimal]:
        """Compatibility view of base price components."""

        return dict(self.base)

    def _base_value(self, name: str) -> Decimal | None:
        for component, value in self.base:
            if component == name:
                return value
        return None

    def format_component(self, name: str) -> str:
        value = self._base_value(name)
        if value is None:
            return "unavailable"
        return format(value, "f")

    def summary(self) -> str:
        if not self.base and not self.overrides:
            return "unavailable"

        if self.base:
            base_summary = ", ".join(
                f"{name}={format(value, 'f')}" for name, value in sorted(self.base)
            )
        else:
            base_summary = "base pricing unavailable"

        parts = [base_summary]
        if self.overrides:
            parts.append(f"conditional overrides: {len(self.overrides)}")
        if self.unknown_fields:
            parts.append(f"unknown fields: {', '.join(self.unknown_fields)}")
        return "; ".join(parts)

    def status(self, required_components: tuple[str, ...]) -> FreeStatus:
        """Classify free status conservatively from pricing metadata.

        Free requires all provided base components to be zero and the required
        components for the model kind to be present. Any positive base price is
        ``paid``. Conditional overrides with positive prices yield
        ``conditional`` (never ``free``). Missing, unknown, negative, or
        unverifiable pricing yields ``unknown``.
        """

        if self.unknown_fields:
            return "unknown"

        base = self.root
        if any(name not in base for name in required_components):
            return "unknown"
        if any(value < 0 for value in base.values()):
            return "unknown"
        if any(value > 0 for value in base.values()):
            return "paid"

        if not self.overrides:
            return "free"

        has_conditional_charge = False
        for override in self.overrides:
            if override.unknown_field_names:
                return "unknown"
            price_items = override.price_items()
            if not price_items:
                return "unknown"
            if any(value < 0 for _, value in price_items):
                return "unknown"
            if any(value > 0 for _, value in price_items):
                has_conditional_charge = True

        return "conditional" if has_conditional_charge else "free"


class OpenRouterModel(BaseModel):
    """Common metadata shared by chat and embedding catalog entries."""

    model_config = ConfigDict(frozen=True, extra="ignore")

    required_pricing_components: ClassVar[tuple[str, ...]] = ("prompt",)

    id: StrictStr = Field(min_length=1)
    name: StrictStr | None = None
    description: StrictStr | None = None
    context_length: StrictInt | None = Field(default=None, ge=0)
    pricing: ModelPricing | None = None

    @field_validator("id")
    @classmethod
    def _validate_id(cls, value: str) -> str:
        if value != value.strip() or any(character.isspace() for character in value):
            raise ValueError("model id must not contain whitespace")
        return value

    @field_validator("name")
    @classmethod
    def _validate_name(cls, value: str | None) -> str | None:
        if value is not None and not value.strip():
            return None
        return value

    @property
    def provider(self) -> str:
        provider, separator, _ = self.id.partition("/")
        return provider if separator and provider else "unknown"

    @property
    def display_name(self) -> str:
        return self.name or self.id

    @property
    def is_free_variant(self) -> bool:
        """Whether the catalog id explicitly marks an OpenRouter ``:free`` variant."""

        return self.id.endswith(":free")

    @property
    def free_status(self) -> FreeStatus:
        if self.pricing is None:
            return "unknown"
        return self.pricing.status(self.required_pricing_components)

    @property
    def is_free(self) -> bool:
        return self.free_status == "free"

    @property
    def pricing_summary(self) -> str:
        if self.pricing is None:
            return "unavailable"
        return self.pricing.summary()


class ChatModel(OpenRouterModel):
    """One entry from the OpenRouter chat model catalog (``/models``)."""

    required_pricing_components: ClassVar[tuple[str, ...]] = ("prompt", "completion")


class EmbeddingModel(OpenRouterModel):
    """One entry from the OpenRouter embedding model catalog."""

    required_pricing_components: ClassVar[tuple[str, ...]] = ("prompt",)


ModelFilterT = TypeVar("ModelFilterT", bound=OpenRouterModel)


def filter_models(
    models: Sequence[ModelFilterT],
    *,
    query: str | None = None,
    free_only: bool = False,
) -> tuple[ModelFilterT, ...]:
    """Filter catalog entries by provider/name/id text and verified free status."""

    normalized_query = query.strip().casefold() if query is not None else ""
    filtered: list[ModelFilterT] = []
    for model in models:
        if free_only and not model.is_free:
            continue
        if normalized_query and not any(
            normalized_query in field.casefold()
            for field in (model.id, model.display_name, model.provider)
        ):
            continue
        filtered.append(model)
    return tuple(filtered)
