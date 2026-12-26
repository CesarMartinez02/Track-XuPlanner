"""FastAPI dependency injection providers for configuration, BYOK resolution, and AI clients."""

from __future__ import annotations

from typing import Annotated

from fastapi import Depends, Header, HTTPException, status

from track_xuplanner.ai.gemini_client import GeminiClient
from track_xuplanner.core.config import Settings, get_settings
from track_xuplanner.core.security import (
    BYOK_HEADER_NAME,
    ByokNotAllowedError,
    InvalidApiKeyError,
    ResolvedApiKey,
    resolve_gemini_api_key,
)
from track_xuplanner.domain.ports import LLMClient


def get_app_settings() -> Settings:
    """Provide active application settings."""
    return get_settings()


def get_resolved_api_key(
    settings: Annotated[Settings, Depends(get_app_settings)],
    x_gemini_api_key: Annotated[
        str | None,
        Header(
            alias=BYOK_HEADER_NAME,
            description=(
                "Optional ephemeral Bring-Your-Own-Key Gemini credential (never persisted)."
            ),
        ),
    ] = None,
) -> ResolvedApiKey:
    """Resolve request-scoped BYOK credential or fallback environment credential."""
    try:
        return resolve_gemini_api_key(settings, byok_header_value=x_gemini_api_key)
    except ByokNotAllowedError as exc:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail=str(exc),
        ) from None
    except InvalidApiKeyError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=str(exc),
        ) from None


def get_llm_client(
    settings: Annotated[Settings, Depends(get_app_settings)],
    resolved_key: Annotated[ResolvedApiKey, Depends(get_resolved_api_key)],
) -> LLMClient:
    """Provide a request-scoped `GeminiClient` bound to the resolved API key."""
    if not resolved_key.is_configured:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=(
                "Gemini API key is not configured. Configure GEMINI_API_KEY on the server "
                "or pass X-Gemini-Api-Key when BYOK is enabled."
            ),
        )
    return GeminiClient(
        resolved_key,
        agent_model=settings.gemini_agent_model,
        light_model=settings.gemini_light_model,
        embedding_model=settings.gemini_embedding_model,
        store_interactions=settings.gemini_store_interactions,
        timeout_seconds=settings.gemini_timeout_seconds,
        max_retries=settings.gemini_max_retries,
    )
