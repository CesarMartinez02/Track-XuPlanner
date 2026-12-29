"""REST v1 endpoints for the Mobility & Disruption Agent with HITL and rate limiting."""

from __future__ import annotations

import time
from collections import deque
from datetime import datetime
from typing import Annotated

from fastapi import APIRouter, Depends, Query, Request
from pydantic import BaseModel, Field

from track_xuplanner.ai.agent.orchestrator import MobilityAgentOrchestrator
from track_xuplanner.ai.rag.retriever import HybridRagRetriever
from track_xuplanner.api.deps import (
    get_action_proposal_repository,
    get_app_settings,
    get_document_repository,
    get_location_repository,
    get_observability_registry,
    get_optional_llm_client,
    get_plan_repository,
    get_preference_repository,
    get_route_provider,
    get_vector_store,
    get_weather_provider,
)
from track_xuplanner.core.config import Settings
from track_xuplanner.core.observability import ObservabilityRegistry
from track_xuplanner.domain.models import (
    CopilotResponse,
    DisruptionType,
    PlanActionProposal,
    ProposalResolutionResult,
    ProposalStatus,
)
from track_xuplanner.domain.ports import (
    ActionProposalRepository,
    DocumentRepository,
    LLMClient,
    LocationRepository,
    PlanRepository,
    PreferenceRepository,
    RateLimitExceededError,
    RouteProvider,
    VectorStore,
    WeatherProvider,
)

router = APIRouter(prefix="/assistant", tags=["assistant"])


class SlidingWindowRateLimiter:
    """In-memory per-client sliding-window rate limiter for AI endpoints (`RSEC-11`)."""

    def __init__(self, max_requests_per_minute: int, *, window_seconds: float = 60.0) -> None:
        self._max_requests = max(1, max_requests_per_minute)
        self._window_seconds = window_seconds
        self._hits: dict[str, deque[float]] = {}

    def check(self, client_key: str) -> None:
        now = time.monotonic()
        cutoff = now - self._window_seconds
        bucket = self._hits.get(client_key)
        if bucket is None:
            bucket = deque()
            self._hits[client_key] = bucket

        while bucket and bucket[0] <= cutoff:
            bucket.popleft()

        if len(bucket) >= self._max_requests:
            raise RateLimitExceededError(
                f"Rate limit exceeded ({self._max_requests} requests/minute). Please retry shortly."
            )

        bucket.append(now)


def enforce_assistant_rate_limit(
    request: Request,
    settings: Annotated[Settings, Depends(get_app_settings)],
) -> None:
    """Enforce configured per-minute rate limit on `/api/v1/assistant/*` (`RSEC-11`)."""
    limiter = getattr(request.app.state, "assistant_rate_limiter", None)
    if not isinstance(limiter, SlidingWindowRateLimiter):
        limiter = SlidingWindowRateLimiter(settings.rate_limit_per_minute)
        request.app.state.assistant_rate_limiter = limiter

    client_host = request.client.host if request.client is not None else "local"
    limiter.check(client_host)


class AssistantQueryRequest(BaseModel):
    """Natural-language question for the mobility, agenda, and reservations copilot (`RF-09`)."""

    question: str = Field(..., min_length=2, max_length=1000)
    reference_time: datetime | None = None


class DisruptionAnalysisRequest(BaseModel):
    """Payload describing a commute or trip disruption requiring 2-3 options (`RF-10`)."""

    disruption_type: DisruptionType
    description: str = Field(..., min_length=3, max_length=1000)
    affected_plan_id: str | None = None
    delay_minutes: int = Field(default=20, ge=0, le=720)
    reference_time: datetime | None = None


class ProposalDecisionRequest(BaseModel):
    """Explicit Human-in-the-Loop confirmation or rejection payload (`RF-11`)."""

    approved: bool


def _build_orchestrator(
    *,
    settings: Settings,
    location_repo: LocationRepository,
    preference_repo: PreferenceRepository,
    plan_repo: PlanRepository,
    proposal_repo: ActionProposalRepository,
    document_repo: DocumentRepository,
    vector_store: VectorStore,
    weather_provider: WeatherProvider,
    route_provider: RouteProvider,
    llm_client: LLMClient | None,
    known_addresses: list[str],
    observability: ObservabilityRegistry,
) -> MobilityAgentOrchestrator:
    rag_retriever = HybridRagRetriever(
        vector_store=vector_store,
        document_repo=document_repo,
        enable_pii_redaction=settings.enable_pii_redaction,
        known_addresses=known_addresses,
        llm_client=llm_client,
        observability=observability,
    )
    return MobilityAgentOrchestrator(
        location_repo=location_repo,
        preference_repo=preference_repo,
        plan_repo=plan_repo,
        proposal_repo=proposal_repo,
        weather_provider=weather_provider,
        route_provider=route_provider,
        rag_retriever=rag_retriever,
        llm_client=llm_client,
        observability=observability,
        enable_pii_redaction=settings.enable_pii_redaction,
    )


@router.post(
    "/query",
    response_model=CopilotResponse,
    dependencies=[Depends(enforce_assistant_rate_limit)],
    summary="Ask the mobility copilot about daily departure times, weather, routes, or bookings",
)
async def query_assistant(
    payload: AssistantQueryRequest,
    settings: Annotated[Settings, Depends(get_app_settings)],
    location_repo: Annotated[LocationRepository, Depends(get_location_repository)],
    preference_repo: Annotated[PreferenceRepository, Depends(get_preference_repository)],
    plan_repo: Annotated[PlanRepository, Depends(get_plan_repository)],
    proposal_repo: Annotated[ActionProposalRepository, Depends(get_action_proposal_repository)],
    document_repo: Annotated[DocumentRepository, Depends(get_document_repository)],
    vector_store: Annotated[VectorStore, Depends(get_vector_store)],
    weather_provider: Annotated[WeatherProvider, Depends(get_weather_provider)],
    route_provider: Annotated[RouteProvider, Depends(get_route_provider)],
    llm_client: Annotated[LLMClient | None, Depends(get_optional_llm_client)],
    observability: Annotated[ObservabilityRegistry, Depends(get_observability_registry)],
) -> CopilotResponse:
    """Execute a bounded read-only agent loop (or deterministic fallback) (`RF-09`)."""
    known_addrs = [
        loc.address_private for loc in await location_repo.list_all() if loc.address_private
    ]
    orchestrator = _build_orchestrator(
        settings=settings,
        location_repo=location_repo,
        preference_repo=preference_repo,
        plan_repo=plan_repo,
        proposal_repo=proposal_repo,
        document_repo=document_repo,
        vector_store=vector_store,
        weather_provider=weather_provider,
        route_provider=route_provider,
        llm_client=llm_client,
        known_addresses=known_addrs,
        observability=observability,
    )
    return await orchestrator.query(
        payload.question,
        reference_time=payload.reference_time,
    )


@router.post(
    "/disruptions",
    response_model=CopilotResponse,
    dependencies=[Depends(enforce_assistant_rate_limit)],
    summary="Generate 2 to 3 structured actionable options for a commute or trip disruption",
)
async def analyze_disruption(
    payload: DisruptionAnalysisRequest,
    settings: Annotated[Settings, Depends(get_app_settings)],
    location_repo: Annotated[LocationRepository, Depends(get_location_repository)],
    preference_repo: Annotated[PreferenceRepository, Depends(get_preference_repository)],
    plan_repo: Annotated[PlanRepository, Depends(get_plan_repository)],
    proposal_repo: Annotated[ActionProposalRepository, Depends(get_action_proposal_repository)],
    document_repo: Annotated[DocumentRepository, Depends(get_document_repository)],
    vector_store: Annotated[VectorStore, Depends(get_vector_store)],
    weather_provider: Annotated[WeatherProvider, Depends(get_weather_provider)],
    route_provider: Annotated[RouteProvider, Depends(get_route_provider)],
    llm_client: Annotated[LLMClient | None, Depends(get_optional_llm_client)],
    observability: Annotated[ObservabilityRegistry, Depends(get_observability_registry)],
) -> CopilotResponse:
    """Combine agenda, weather, routing, and RAG rules into 2-3 HITL options (`RF-10`)."""
    known_addrs = [
        loc.address_private for loc in await location_repo.list_all() if loc.address_private
    ]
    orchestrator = _build_orchestrator(
        settings=settings,
        location_repo=location_repo,
        preference_repo=preference_repo,
        plan_repo=plan_repo,
        proposal_repo=proposal_repo,
        document_repo=document_repo,
        vector_store=vector_store,
        weather_provider=weather_provider,
        route_provider=route_provider,
        llm_client=llm_client,
        known_addresses=known_addrs,
        observability=observability,
    )
    return await orchestrator.handle_disruption(
        disruption_type=payload.disruption_type,
        description=payload.description,
        affected_plan_id=payload.affected_plan_id,
        delay_minutes=payload.delay_minutes,
        reference_time=payload.reference_time,
    )


@router.get(
    "/proposals",
    response_model=list[PlanActionProposal],
    summary="List pending or resolved Human-in-the-Loop plan modification proposals",
)
async def list_action_proposals(
    proposal_repo: Annotated[ActionProposalRepository, Depends(get_action_proposal_repository)],
    proposal_status: Annotated[ProposalStatus | None, Query(alias="status")] = None,
) -> list[PlanActionProposal]:
    """List persisted HITL action proposals filtered optionally by status (`RF-11`)."""
    return await proposal_repo.list_proposals(status=proposal_status)


@router.post(
    "/actions/{proposal_id}/confirm",
    response_model=ProposalResolutionResult,
    summary="Explicitly confirm or reject a proposed agenda modification (Human-in-the-Loop)",
)
async def confirm_action_proposal(
    proposal_id: str,
    payload: ProposalDecisionRequest,
    settings: Annotated[Settings, Depends(get_app_settings)],
    location_repo: Annotated[LocationRepository, Depends(get_location_repository)],
    preference_repo: Annotated[PreferenceRepository, Depends(get_preference_repository)],
    plan_repo: Annotated[PlanRepository, Depends(get_plan_repository)],
    proposal_repo: Annotated[ActionProposalRepository, Depends(get_action_proposal_repository)],
    document_repo: Annotated[DocumentRepository, Depends(get_document_repository)],
    vector_store: Annotated[VectorStore, Depends(get_vector_store)],
    weather_provider: Annotated[WeatherProvider, Depends(get_weather_provider)],
    route_provider: Annotated[RouteProvider, Depends(get_route_provider)],
    observability: Annotated[ObservabilityRegistry, Depends(get_observability_registry)],
) -> ProposalResolutionResult:
    """Apply (`approved=true`) or discard (`approved=false`) a pending HITL proposal (`RF-11`)."""
    orchestrator = _build_orchestrator(
        settings=settings,
        location_repo=location_repo,
        preference_repo=preference_repo,
        plan_repo=plan_repo,
        proposal_repo=proposal_repo,
        document_repo=document_repo,
        vector_store=vector_store,
        weather_provider=weather_provider,
        route_provider=route_provider,
        llm_client=None,
        known_addresses=[],
        observability=observability,
    )
    return await orchestrator.resolve_action_proposal(
        proposal_id,
        approved=payload.approved,
    )
