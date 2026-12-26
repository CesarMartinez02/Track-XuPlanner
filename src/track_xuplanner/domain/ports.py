"""Hexagonal ports (protocols) and sanitized DTOs for AI and external providers."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, Literal, Protocol, runtime_checkable

ModelTier = Literal["agent", "light"]


class LLMProviderError(Exception):
    """Sanitized domain exception representing an upstream LLM provider failure."""

    def __init__(
        self,
        message: str,
        *,
        status_code: int | None = None,
        retryable: bool = False,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.retryable = retryable


class LLMAuthenticationError(LLMProviderError):
    """Raised when the upstream LLM provider rejects the supplied API key (401/403)."""


class LLMRateLimitError(LLMProviderError):
    """Raised when the upstream LLM provider throttles requests (429)."""


class LLMTimeoutError(LLMProviderError):
    """Raised when an upstream LLM call exceeds the configured timeout."""


@dataclass(frozen=True, slots=True)
class TokenUsage:
    """Normalized token accounting metadata without prompt/response payload retention."""

    input_tokens: int = 0
    output_tokens: int = 0
    thought_tokens: int = 0
    total_tokens: int = 0


@dataclass(frozen=True, slots=True)
class LLMGenerationResult:
    """Normalized result returned by an LLM text/interaction call."""

    text: str
    model: str
    latency_ms: float
    stored: bool
    usage: TokenUsage = field(default_factory=TokenUsage)


@dataclass(frozen=True, slots=True)
class EmbeddingResult:
    """Normalized vector embeddings returned by an embedding model."""

    embeddings: list[list[float]]
    model: str
    latency_ms: float


@runtime_checkable
class LLMClient(Protocol):
    """Port interface for LLM text generation and vector embeddings."""

    async def generate_text(
        self,
        prompt: str | list[dict[str, Any]],
        *,
        tier: ModelTier = "agent",
        system_instruction: str | None = None,
        max_output_tokens: int | None = None,
    ) -> LLMGenerationResult:
        """Execute a privacy-safe interaction against the configured LLM tier."""
        ...

    async def embed_texts(
        self,
        texts: Sequence[str],
        *,
        output_dimensionality: int | None = None,
    ) -> EmbeddingResult:
        """Compute vector embeddings for one or more text segments."""
        ...
