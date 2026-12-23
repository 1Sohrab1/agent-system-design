"""OpenRouter model catalog contracts and client."""

from study_agent.catalog.client import (
    CatalogResult,
    HttpResponse,
    HttpsTransport,
    HttpTransport,
    OpenRouterModelCatalogClient,
    SkippedModelEntry,
)
from study_agent.catalog.errors import (
    ModelCatalogAccessDeniedError,
    ModelCatalogConfigurationError,
    ModelCatalogError,
    ModelCatalogRequestError,
    ModelCatalogResponseError,
    ModelSelectionError,
)
from study_agent.catalog.models import (
    ChatModel,
    EmbeddingModel,
    FreeStatus,
    ModelPricing,
    OpenRouterModel,
    PricingOverride,
    filter_models,
)

__all__ = [
    "CatalogResult",
    "ChatModel",
    "EmbeddingModel",
    "FreeStatus",
    "HttpResponse",
    "HttpTransport",
    "HttpsTransport",
    "ModelCatalogAccessDeniedError",
    "ModelCatalogConfigurationError",
    "ModelCatalogError",
    "ModelCatalogRequestError",
    "ModelCatalogResponseError",
    "ModelPricing",
    "ModelSelectionError",
    "OpenRouterModel",
    "OpenRouterModelCatalogClient",
    "PricingOverride",
    "SkippedModelEntry",
    "filter_models",
]
