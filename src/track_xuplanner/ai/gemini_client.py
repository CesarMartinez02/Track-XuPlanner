"""Official Google Gemini (`google-genai`) adapter using the Interactions API with `store=False`."""

from __future__ import annotations

import asyncio
import logging
import secrets
import time
from collections.abc import Awaitable, Callable, Sequence
from typing import Any

import httpx
from google import genai
from google.genai import types

from track_xuplanner.core.logging import redact_sensitive_text
from track_xuplanner.core.security import ResolvedApiKey
from track_xuplanner.domain.ports import (
    EmbeddingResult,
    LLMAuthenticationError,
    LLMGenerationResult,
    LLMProviderError,
    LLMRateLimitError,
    LLMTimeoutError,
    ModelTier,
    TokenUsage,
)

logger = logging.getLogger(__name__)
_SECURE_RNG = secrets.SystemRandom()

SdkClientFactory = Callable[[str, float], Any]
AsyncSleepFunc = Callable[[float], Awaitable[None]]

_RETRYABLE_STATUS_CODES = frozenset({408, 429, 500, 502, 503, 504})
_AUTH_STATUS_CODES = frozenset({401, 403})


def _default_sdk_client_factory(raw_api_key: str, timeout_seconds: float) -> Any:
    """Create a `google.genai.Client` configured with explicit HTTP timeout in milliseconds."""
    timeout_ms = max(1000, int(timeout_seconds * 1000))
    return genai.Client(
        api_key=raw_api_key,
        http_options=types.HttpOptions(timeout=timeout_ms),
    )


def _extract_status_code(exc: Exception) -> int | None:
    """Extract HTTP status code from google-genai or httpx exceptions if present."""
    for attr in ("code", "status_code"):
        val = getattr(exc, attr, None)
        if isinstance(val, int) and 100 <= val <= 599:
            return val
    response = getattr(exc, "response", None)
    if response is not None:
        resp_code = getattr(response, "status_code", None)
        if isinstance(resp_code, int) and 100 <= resp_code <= 599:
            return resp_code
    return None


def _classify_and_sanitize_exception(exc: Exception, raw_secret: str) -> LLMProviderError:
    """Convert raw SDK/network errors into sanitized domain errors without leaking secrets."""
    if isinstance(exc, LLMProviderError):
        return exc

    safe_detail = redact_sensitive_text(str(exc), extra_secrets=(raw_secret,))

    if isinstance(exc, (TimeoutError, asyncio.TimeoutError, httpx.TimeoutException)):
        return LLMTimeoutError(
            f"Gemini request timed out: {safe_detail or 'deadline exceeded'}",
            status_code=504,
            retryable=True,
        )

    status_code = _extract_status_code(exc)
    if status_code in _AUTH_STATUS_CODES:
        return LLMAuthenticationError(
            "Gemini authentication failed. Verify the configured API key.",
            status_code=status_code,
            retryable=False,
        )
    if status_code == 429:
        return LLMRateLimitError(
            f"Gemini rate limit reached: {safe_detail or 'too many requests'}",
            status_code=429,
            retryable=True,
        )
    if status_code in _RETRYABLE_STATUS_CODES:
        return LLMProviderError(
            f"Temporary Gemini upstream failure ({status_code}): {safe_detail}",
            status_code=status_code,
            retryable=True,
        )
    if isinstance(exc, httpx.TransportError):
        return LLMProviderError(
            f"Gemini network transport error: {safe_detail}",
            status_code=None,
            retryable=True,
        )

    return LLMProviderError(
        f"Gemini request failed: {safe_detail}",
        status_code=status_code,
        retryable=False,
    )


def _extract_token_usage(interaction: Any) -> TokenUsage:
    """Extract normalized token usage counters from an Interaction object."""
    usage = getattr(interaction, "usage", None)
    if usage is None:
        return TokenUsage()
    return TokenUsage(
        input_tokens=int(getattr(usage, "total_input_tokens", 0) or 0),
        output_tokens=int(getattr(usage, "total_output_tokens", 0) or 0),
        thought_tokens=int(getattr(usage, "total_thought_tokens", 0) or 0),
        total_tokens=int(getattr(usage, "total_tokens", 0) or 0),
    )


class GeminiClient:
    """Privacy-first adapter over `google-genai` Interactions API and Embeddings API."""

    def __init__(
        self,
        api_key: ResolvedApiKey,
        *,
        agent_model: str = "gemini-4-hydrogen",
        light_model: str = "gemini-3.5-flash-lite",
        embedding_model: str = "gemini-embedding-001",
        store_interactions: bool = False,
        timeout_seconds: float = 30.0,
        max_retries: int = 3,
        base_backoff_seconds: float = 0.5,
        max_backoff_seconds: float = 8.0,
        sdk_client_factory: SdkClientFactory = _default_sdk_client_factory,
        sleep_func: AsyncSleepFunc = asyncio.sleep,
    ) -> None:
        if timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be positive.")
        if max_retries < 0:
            raise ValueError("max_retries cannot be negative.")

        self._api_key = api_key
        self._agent_model = agent_model
        self._light_model = light_model
        self._embedding_model = embedding_model
        self._store_interactions = store_interactions
        self._timeout_seconds = timeout_seconds
        self._max_retries = max_retries
        self._base_backoff_seconds = base_backoff_seconds
        self._max_backoff_seconds = max_backoff_seconds
        self._sdk_client_factory = sdk_client_factory
        self._sleep_func = sleep_func

    def __repr__(self) -> str:
        return (
            f"GeminiClient(key_source={self._api_key.source!r}, "
            f"agent_model={self._agent_model!r}, "
            f"light_model={self._light_model!r}, "
            f"store_interactions={self._store_interactions})"
        )

    def _select_model(self, tier: ModelTier) -> str:
        return self._light_model if tier == "light" else self._agent_model

    def _compute_backoff(self, attempt: int) -> float:
        exponential = min(
            self._max_backoff_seconds,
            self._base_backoff_seconds * (2**attempt),
        )
        jitter = _SECURE_RNG.uniform(0.0, 0.25 * self._base_backoff_seconds)
        return exponential + jitter

    async def _execute_with_retry(
        self,
        operation_name: str,
        raw_secret: str,
        coro_factory: Callable[[], Awaitable[Any]],
    ) -> Any:
        """Run an async SDK call with timeout enforcement, exponential backoff, and safe logging."""
        last_error: LLMProviderError | None = None
        total_attempts = self._max_retries + 1

        for attempt in range(total_attempts):
            try:
                return await asyncio.wait_for(
                    coro_factory(),
                    timeout=self._timeout_seconds,
                )
            except Exception as exc:
                sanitized_error = _classify_and_sanitize_exception(exc, raw_secret)
                last_error = sanitized_error
                is_last_attempt = attempt >= self._max_retries

                if not sanitized_error.retryable or is_last_attempt:
                    logger.warning(
                        "Gemini %s failed permanently on attempt %d/%d (status=%s, retryable=%s)",
                        operation_name,
                        attempt + 1,
                        total_attempts,
                        sanitized_error.status_code,
                        sanitized_error.retryable,
                    )
                    raise sanitized_error from None

                delay = self._compute_backoff(attempt)
                logger.info(
                    "Gemini %s transient error on attempt %d/%d (status=%s); retrying in %.2fs",
                    operation_name,
                    attempt + 1,
                    total_attempts,
                    sanitized_error.status_code,
                    delay,
                )
                await self._sleep_func(delay)

        raise last_error or LLMProviderError(
            "Gemini request exhausted retries."
        )  # pragma: no cover

    async def generate_text(
        self,
        prompt: str | list[dict[str, Any]],
        *,
        tier: ModelTier = "agent",
        system_instruction: str | None = None,
        max_output_tokens: int | None = None,
    ) -> LLMGenerationResult:
        """Execute a stateless/privacy-safe Gemini interaction (`store=False` by default)."""
        if isinstance(prompt, str) and not prompt.strip():
            raise ValueError("prompt cannot be empty.")
        if isinstance(prompt, list) and not prompt:
            raise ValueError("prompt turn list cannot be empty.")

        raw_key = self._api_key.require_secret_value()
        model_name = self._select_model(tier)

        request_kwargs: dict[str, Any] = {
            "model": model_name,
            "input": prompt,
            "store": self._store_interactions,
        }
        if system_instruction:
            request_kwargs["system_instruction"] = system_instruction
        if max_output_tokens is not None:
            if max_output_tokens <= 0:
                raise ValueError("max_output_tokens must be greater than zero.")
            request_kwargs["generation_config"] = {"max_output_tokens": max_output_tokens}

        started = time.perf_counter()

        async def _call_interactions() -> Any:
            sdk_client = self._sdk_client_factory(raw_key, self._timeout_seconds)
            aio_surface = sdk_client.aio
            if hasattr(aio_surface, "__aenter__"):
                async with aio_surface as aclient:
                    return await aclient.interactions.create(**request_kwargs)
            return await aio_surface.interactions.create(**request_kwargs)

        interaction = await self._execute_with_retry(
            "interactions.create",
            raw_key,
            _call_interactions,
        )
        elapsed_ms = round((time.perf_counter() - started) * 1000.0, 2)
        output_text = getattr(interaction, "output_text", None) or ""
        usage = _extract_token_usage(interaction)

        logger.info(
            "Gemini interaction completed (model=%s, store=%s, total_tokens=%d, latency_ms=%.2f)",
            model_name,
            self._store_interactions,
            usage.total_tokens,
            elapsed_ms,
        )

        return LLMGenerationResult(
            text=output_text,
            model=model_name,
            latency_ms=elapsed_ms,
            stored=self._store_interactions,
            usage=usage,
        )

    async def embed_texts(
        self,
        texts: Sequence[str],
        *,
        output_dimensionality: int | None = None,
    ) -> EmbeddingResult:
        """Generate vector embeddings via `gemini-embedding-001`."""
        cleaned_texts = [t for t in texts if t and t.strip()]
        if not cleaned_texts:
            raise ValueError("texts must contain at least one non-empty string.")

        raw_key = self._api_key.require_secret_value()
        embed_kwargs: dict[str, Any] = {
            "model": self._embedding_model,
            "contents": list(cleaned_texts),
        }
        if output_dimensionality is not None:
            if output_dimensionality <= 0:
                raise ValueError("output_dimensionality must be greater than zero.")
            embed_kwargs["config"] = types.EmbedContentConfig(
                output_dimensionality=output_dimensionality
            )

        started = time.perf_counter()

        async def _call_embed() -> Any:
            sdk_client = self._sdk_client_factory(raw_key, self._timeout_seconds)
            aio_surface = sdk_client.aio
            if hasattr(aio_surface, "__aenter__"):
                async with aio_surface as aclient:
                    return await aclient.models.embed_content(**embed_kwargs)
            return await aio_surface.models.embed_content(**embed_kwargs)

        response = await self._execute_with_retry(
            "models.embed_content",
            raw_key,
            _call_embed,
        )
        elapsed_ms = round((time.perf_counter() - started) * 1000.0, 2)

        raw_embeddings = getattr(response, "embeddings", None) or []
        vectors: list[list[float]] = [
            [float(v) for v in (getattr(item, "values", None) or [])] for item in raw_embeddings
        ]

        logger.info(
            "Gemini embeddings completed (model=%s, count=%d, latency_ms=%.2f)",
            self._embedding_model,
            len(vectors),
            elapsed_ms,
        )

        return EmbeddingResult(
            embeddings=vectors,
            model=self._embedding_model,
            latency_ms=elapsed_ms,
        )
