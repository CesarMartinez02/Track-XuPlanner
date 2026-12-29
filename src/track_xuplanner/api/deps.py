"""FastAPI dependency injection providers for configuration, persistence, mobility, and AI."""

from __future__ import annotations

from collections.abc import AsyncIterator
from typing import Annotated, cast

import httpx
from fastapi import Depends, Header, HTTPException, Request, status
from sqlalchemy.ext.asyncio import AsyncSession

from track_xuplanner.adapters.db.repositories import (
    SQLAlchemyActionProposalRepository,
    SQLAlchemyDocumentRepository,
    SQLAlchemyLocationRepository,
    SQLAlchemyPlanRepository,
    SQLAlchemyPreferenceRepository,
)
from track_xuplanner.adapters.db.session import DatabaseManager
from track_xuplanner.adapters.routing.providers import (
    OpenRouteServiceProvider,
    OsrmRouteProvider,
    ResilientRouteProvider,
)
from track_xuplanner.adapters.vector_store.sqlite_hybrid_store import SqliteHybridVectorStore
from track_xuplanner.adapters.weather.open_meteo import OpenMeteoWeatherProvider
from track_xuplanner.ai.gemini_client import GeminiClient
from track_xuplanner.core.config import Settings, get_settings
from track_xuplanner.core.observability import ObservabilityRegistry
from track_xuplanner.core.security import (
    BYOK_HEADER_NAME,
    ByokNotAllowedError,
    InvalidApiKeyError,
    ResolvedApiKey,
    resolve_gemini_api_key,
)
from track_xuplanner.domain.ports import (
    ActionProposalRepository,
    DocumentRepository,
    LLMClient,
    LocationRepository,
    PlanRepository,
    PreferenceRepository,
    RouteProvider,
    VectorStore,
    WeatherProvider,
)


def get_app_settings() -> Settings:
    """Provide active application settings."""
    return get_settings()


def get_observability_registry(request: Request) -> ObservabilityRegistry:
    """Provide app-scoped `ObservabilityRegistry` storing strictly sanitized AI Ops metrics."""
    existing = getattr(request.app.state, "observability_registry", None)
    if isinstance(existing, ObservabilityRegistry):
        return existing
    registry = ObservabilityRegistry()
    request.app.state.observability_registry = registry
    return registry


def build_weather_provider(
    settings: Settings,
    *,
    http_client: httpx.AsyncClient | None = None,
) -> WeatherProvider:
    """Construct the configured `OpenMeteoWeatherProvider` instance."""
    return OpenMeteoWeatherProvider(
        base_url=settings.open_meteo_base_url,
        timeout_seconds=settings.external_api_timeout_seconds,
        max_retries=settings.external_api_max_retries,
        cache_ttl_seconds=settings.weather_cache_ttl_seconds,
        http_client=http_client,
    )


def build_route_provider(
    settings: Settings,
    *,
    http_client: httpx.AsyncClient | None = None,
) -> RouteProvider:
    """Construct dual routing provider (ORS when key configured, else OSRM) + degraded fallback."""
    osrm = OsrmRouteProvider(
        base_url=settings.osrm_base_url,
        timeout_seconds=settings.external_api_timeout_seconds,
        max_retries=settings.external_api_max_retries,
        http_client=http_client,
    )
    if settings.openrouteservice_api_key is not None:
        ors = OpenRouteServiceProvider(
            settings.openrouteservice_api_key,
            base_url=settings.openrouteservice_base_url,
            timeout_seconds=settings.external_api_timeout_seconds,
            max_retries=settings.external_api_max_retries,
            http_client=http_client,
        )
        return ResilientRouteProvider(
            primary=ors,
            secondary=osrm,
            enable_degraded_fallback=True,
        )
    return ResilientRouteProvider(
        primary=osrm,
        secondary=None,
        enable_degraded_fallback=True,
    )


async def _ensure_db_manager(request: Request, settings: Settings) -> DatabaseManager:
    """Retrieve or lazily initialize `DatabaseManager` on `app.state` (supports ASGITransport)."""
    state = request.app.state
    db_manager = getattr(state, "db_manager", None)
    if not isinstance(db_manager, DatabaseManager):
        db_manager = DatabaseManager(settings.database_url)
        state.db_manager = db_manager
        state.db_schema_ready = False

    if not getattr(state, "db_schema_ready", False):
        await db_manager.init_schema()
        state.db_schema_ready = True

    return db_manager


async def get_db_session(
    request: Request,
    settings: Annotated[Settings, Depends(get_app_settings)],
) -> AsyncIterator[AsyncSession]:
    """Yield a request-scoped async SQLAlchemy session."""
    db_manager = await _ensure_db_manager(request, settings)
    async with db_manager.create_session() as session:
        yield session


def get_location_repository(
    session: Annotated[AsyncSession, Depends(get_db_session)],
) -> LocationRepository:
    """Provide `LocationRepository` backed by the active request session."""
    return SQLAlchemyLocationRepository(session)


def get_preference_repository(
    session: Annotated[AsyncSession, Depends(get_db_session)],
) -> PreferenceRepository:
    """Provide `PreferenceRepository` backed by the active request session."""
    return SQLAlchemyPreferenceRepository(session)


def get_plan_repository(
    session: Annotated[AsyncSession, Depends(get_db_session)],
) -> PlanRepository:
    """Provide `PlanRepository` backed by the active request session."""
    return SQLAlchemyPlanRepository(session)


def get_document_repository(
    session: Annotated[AsyncSession, Depends(get_db_session)],
) -> DocumentRepository:
    """Provide `DocumentRepository` backed by the active request session."""
    return SQLAlchemyDocumentRepository(session)


def get_action_proposal_repository(
    session: Annotated[AsyncSession, Depends(get_db_session)],
) -> ActionProposalRepository:
    """Provide `ActionProposalRepository` backed by the active request session."""
    return SQLAlchemyActionProposalRepository(session)


def get_vector_store(
    request: Request,
    settings: Annotated[Settings, Depends(get_app_settings)],
) -> VectorStore:
    """Provide app-scoped `SqliteHybridVectorStore` rooted in `VECTOR_STORE_DIR`."""
    existing = getattr(request.app.state, "vector_store", None)
    if existing is not None:
        return cast(VectorStore, existing)
    store = SqliteHybridVectorStore(settings.vector_store_dir)
    request.app.state.vector_store = store
    return store


def get_weather_provider(
    request: Request,
    settings: Annotated[Settings, Depends(get_app_settings)],
) -> WeatherProvider:
    """Provide app-scoped `WeatherProvider` (preserving TTL forecast cache across requests)."""
    existing = getattr(request.app.state, "weather_provider", None)
    if existing is not None:
        return cast(WeatherProvider, existing)
    http_client = getattr(request.app.state, "http_client", None)
    provider = build_weather_provider(settings, http_client=http_client)
    request.app.state.weather_provider = provider
    return provider


def get_route_provider(
    request: Request,
    settings: Annotated[Settings, Depends(get_app_settings)],
) -> RouteProvider:
    """Provide app-scoped `RouteProvider` (ORS/OSRM + degraded Haversine fallback)."""
    existing = getattr(request.app.state, "route_provider", None)
    if existing is not None:
        return cast(RouteProvider, existing)
    http_client = getattr(request.app.state, "http_client", None)
    provider = build_route_provider(settings, http_client=http_client)
    request.app.state.route_provider = provider
    return provider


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


def get_optional_llm_client(
    settings: Annotated[Settings, Depends(get_app_settings)],
    resolved_key: Annotated[ResolvedApiKey, Depends(get_resolved_api_key)],
) -> LLMClient | None:
    """Provide a request-scoped `GeminiClient` when configured, or `None` for local fallback."""
    if not resolved_key.is_configured:
        return None
    return GeminiClient(
        resolved_key,
        agent_model=settings.gemini_agent_model,
        light_model=settings.gemini_light_model,
        embedding_model=settings.gemini_embedding_model,
        store_interactions=settings.gemini_store_interactions,
        timeout_seconds=settings.gemini_timeout_seconds,
        max_retries=settings.gemini_max_retries,
    )


def get_llm_client(
    optional_client: Annotated[LLMClient | None, Depends(get_optional_llm_client)],
) -> LLMClient:
    """Provide a required `GeminiClient`, raising 503 if no API key is configured."""
    if optional_client is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=(
                "Gemini API key is not configured. Configure GEMINI_API_KEY on the server "
                "or pass X-Gemini-Api-Key when BYOK is enabled."
            ),
        )
    return optional_client
