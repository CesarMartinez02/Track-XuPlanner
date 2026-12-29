"""Health and zero-leakage security/configuration verification endpoints."""

from __future__ import annotations

from typing import Annotated, Literal

from fastapi import APIRouter, Depends
from pydantic import BaseModel, Field

from track_xuplanner import __version__
from track_xuplanner.api.deps import (
    get_app_settings,
    get_observability_registry,
    get_resolved_api_key,
)
from track_xuplanner.core.config import AppEnvironment, Settings
from track_xuplanner.core.observability import ObservabilityRegistry, ObservabilitySnapshot
from track_xuplanner.core.security import ApiKeySource, ResolvedApiKey

router = APIRouter(prefix="/health", tags=["health"])


class HealthResponse(BaseModel):
    """Liveness payload for container and service probes."""

    status: Literal["ok"] = "ok"
    service: str = "track-xuplanner"
    version: str = Field(default=__version__)
    environment: AppEnvironment


class ModelConfigSummary(BaseModel):
    """Configured Gemini model identifiers (non-sensitive)."""

    agent: str
    light: str
    embedding: str


class ConfigVerificationResponse(BaseModel):
    """Safe configuration verification payload (RF-13: never exposes secret values)."""

    gemini_configured: bool
    key_source: ApiKeySource
    allow_byok_header: bool
    store_interactions: bool
    pii_redaction_enabled: bool
    models: ModelConfigSummary


@router.get("", response_model=HealthResponse, summary="Service liveness probe")
async def get_health(
    settings: Annotated[Settings, Depends(get_app_settings)],
) -> HealthResponse:
    """Return current operational status and non-sensitive service metadata."""
    return HealthResponse(
        environment=settings.app_env,
    )


@router.get(
    "/config",
    response_model=ConfigVerificationResponse,
    summary="Verify Gemini credential availability without exposing secrets",
)
async def verify_configuration(
    settings: Annotated[Settings, Depends(get_app_settings)],
    resolved_key: Annotated[ResolvedApiKey, Depends(get_resolved_api_key)],
) -> ConfigVerificationResponse:
    """Report whether a valid API key source is active without ever revealing the key (RF-13)."""
    return ConfigVerificationResponse(
        gemini_configured=resolved_key.is_configured,
        key_source=resolved_key.source,
        allow_byok_header=settings.allow_byok_header,
        store_interactions=settings.gemini_store_interactions,
        pii_redaction_enabled=settings.enable_pii_redaction,
        models=ModelConfigSummary(
            agent=settings.gemini_agent_model,
            light=settings.gemini_light_model,
            embedding=settings.gemini_embedding_model,
        ),
    )


@router.get(
    "/metrics",
    response_model=ObservabilitySnapshot,
    summary="Inspect sanitized AI Ops latency, token, prompt version, and tool metrics",
)
async def get_observability_metrics(
    registry: Annotated[ObservabilityRegistry, Depends(get_observability_registry)],
) -> ObservabilitySnapshot:
    """Return aggregated operational AI metrics with zero PII or secret exposure (`RNF-04`)."""
    return registry.snapshot()
