"""Immutable configuration for grounded answer generation.

Provider identity, credentials, model selection, timeouts, and token limits live
in existing configuration objects (``Settings``, ``ChatConfig``,
``RetrievalConfig``, and ``ConversationConfig``). This module adds only the
character bounds required to build a bounded prompt.
"""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field, StrictInt


class GenerationConfig(BaseModel):
    """Character bounds for question, evidence, and history in one prompt.

    Limits are Unicode character counts, not token counts. Evidence that does
    not fit is excluded as whole items rather than silently truncated.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    max_question_chars: StrictInt = Field(
        default=2_000,
        ge=1,
        le=10_000,
        description="Maximum allowed characters in one student question.",
    )
    max_evidence_chars: StrictInt = Field(
        default=12_000,
        ge=1,
        le=200_000,
        description="Maximum total characters of retrieved evidence text included in one prompt.",
    )
    max_history_chars: StrictInt = Field(
        default=6_000,
        ge=0,
        le=100_000,
        description=(
            "Maximum total characters of prior conversation messages included in one prompt."
        ),
    )
