"""Injectable chat completion contracts, configuration, and OpenRouter provider."""

from study_agent.chat.config import ChatConfig
from study_agent.chat.errors import (
    ChatConfigurationError,
    ChatError,
    ChatInputError,
    ChatProviderError,
    ChatResponseError,
    ChatTimeoutError,
)
from study_agent.chat.models import (
    ChatMessage,
    ChatResponse,
    ChatRole,
    ChatUsage,
)
from study_agent.chat.provider import ChatProvider, OpenRouterChatProvider
from study_agent.chat.transport import (
    ChatHttpResponse,
    ChatHttpTransport,
    UrllibChatTransport,
)

__all__ = [
    "ChatConfig",
    "ChatConfigurationError",
    "ChatError",
    "ChatHttpResponse",
    "ChatHttpTransport",
    "ChatInputError",
    "ChatMessage",
    "ChatProvider",
    "ChatProviderError",
    "ChatResponse",
    "ChatResponseError",
    "ChatRole",
    "ChatTimeoutError",
    "ChatUsage",
    "OpenRouterChatProvider",
    "UrllibChatTransport",
]
