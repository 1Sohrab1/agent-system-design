"""Chat transport contracts reusing the hardened shared HTTPS POST transport.

The existing embedding transport already enforces HTTPS, refuses redirects,
bounds response-body size, and always closes responses. It is protocol-generic
(``post(url, headers, body, timeout)``), so chat requests reuse it instead of
duplicating transport code. Chat-specific failures are mapped by the chat
provider into typed chat errors.
"""

from __future__ import annotations

from study_agent.embeddings.transport import (
    EmbeddingHttpResponse as ChatHttpResponse,
)
from study_agent.embeddings.transport import (
    EmbeddingHttpTransport as ChatHttpTransport,
)
from study_agent.embeddings.transport import (
    UrllibEmbeddingTransport as UrllibChatTransport,
)

__all__ = [
    "ChatHttpResponse",
    "ChatHttpTransport",
    "UrllibChatTransport",
]
