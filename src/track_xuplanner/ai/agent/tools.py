"""Allowlisted, strictly-typed read-only tools for the Mobility Agent (`RSEC-10`, `RF-11`)."""

from __future__ import annotations

import json
import time
from datetime import UTC, datetime
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from track_xuplanner.ai.guardrails.injection_guard import wrap_untrusted_chunk
from track_xuplanner.ai.guardrails.pii_redactor import PIIRedactionSession
from track_xuplanner.ai.rag.retriever import HybridRagRetriever
from track_xuplanner.domain.models import (
    DocumentCitation,
    PlanStatus,
    ToolInvocationMetric,
    TransportMode,
    ensure_utc,
)
from track_xuplanner.domain.ports import (
    ExternalToolError,
    LLMToolCall,
    LLMToolResult,
    LocationRepository,
    PlanRepository,
    PreferenceRepository,
    RouteProvider,
    ToolDefinition,
    UnauthorizedToolError,
    WeatherProvider,
)

# Strict closed allowlist: zero write/delete tools (all mutations require HITL confirmation RF-11)
ALLOWED_AGENT_TOOLS: frozenset[str] = frozenset(
    {
        "get_agenda_context",
        "get_weather_forecast",
        "estimate_travel_route",
        "query_reservation_documents",
    }
)


class GetAgendaContextArgs(BaseModel):
    """Strict input contract for `get_agenda_context`."""

    model_config = ConfigDict(extra="forbid")

    start_from_iso: str | None = None
    end_until_iso: str | None = None
    status: PlanStatus | None = "scheduled"


class GetWeatherForecastArgs(BaseModel):
    """Strict input contract for `get_weather_forecast`."""

    model_config = ConfigDict(extra="forbid")

    location_alias: str = Field(..., min_length=1, max_length=64)
    target_time_iso: str | None = None
    window_hours: int = Field(default=3, ge=1, le=12)


class EstimateTravelRouteArgs(BaseModel):
    """Strict input contract for `estimate_travel_route`."""

    model_config = ConfigDict(extra="forbid")

    origin_alias: str = Field(..., min_length=1, max_length=64)
    destination_alias: str = Field(..., min_length=1, max_length=64)
    mode: TransportMode | None = None


class QueryReservationDocumentsArgs(BaseModel):
    """Strict input contract for `query_reservation_documents`."""

    model_config = ConfigDict(extra="forbid")

    question: str = Field(..., min_length=2, max_length=500)
    top_k: int = Field(default=3, ge=1, le=6)


def _parse_optional_iso(raw_iso: str | None) -> datetime | None:
    if raw_iso is None or not raw_iso.strip():
        return None
    cleaned = raw_iso.strip().replace("Z", "+00:00")
    return ensure_utc(datetime.fromisoformat(cleaned))


def get_allowlisted_tool_definitions() -> tuple[ToolDefinition, ...]:
    """Return Interactions API function declarations for the 4 allowlisted read-only tools."""
    return (
        ToolDefinition(
            name="get_agenda_context",
            description=(
                "Retrieve user mobility preferences, available location aliases (without street "
                "addresses), and scheduled agenda plans within an optional ISO-8601 time range."
            ),
            parameters_json_schema={
                "type": "object",
                "properties": {
                    "start_from_iso": {
                        "type": "string",
                        "description": "Optional ISO-8601 lower bound datetime.",
                    },
                    "end_until_iso": {
                        "type": "string",
                        "description": "Optional ISO-8601 upper bound datetime.",
                    },
                    "status": {
                        "type": "string",
                        "enum": ["scheduled", "completed", "cancelled"],
                        "description": "Filter plans by status (defaults to scheduled).",
                    },
                },
            },
        ),
        ToolDefinition(
            name="get_weather_forecast",
            description=(
                "Fetch hourly temperature, rain probability, precipitation, and rain-risk flag "
                "for a saved location alias around a target ISO-8601 time."
            ),
            parameters_json_schema={
                "type": "object",
                "properties": {
                    "location_alias": {
                        "type": "string",
                        "description": "Registered place alias such as 'Casa' or 'Oficina'.",
                    },
                    "target_time_iso": {
                        "type": "string",
                        "description": "Optional target ISO-8601 datetime (defaults to now).",
                    },
                    "window_hours": {
                        "type": "integer",
                        "description": "Forecast window hours (1 to 12).",
                    },
                },
                "required": ["location_alias"],
            },
        ),
        ToolDefinition(
            name="estimate_travel_route",
            description=(
                "Estimate travel distance (km) and duration (minutes) between two saved "
                "location aliases for a transport mode (walking, cycling, driving, transit)."
            ),
            parameters_json_schema={
                "type": "object",
                "properties": {
                    "origin_alias": {
                        "type": "string",
                        "description": "Origin location alias (e.g. 'Casa').",
                    },
                    "destination_alias": {
                        "type": "string",
                        "description": "Destination location alias (e.g. 'Oficina').",
                    },
                    "mode": {
                        "type": "string",
                        "enum": ["walking", "cycling", "driving", "transit"],
                        "description": "Optional transport mode override.",
                    },
                },
                "required": ["origin_alias", "destination_alias"],
            },
        ),
        ToolDefinition(
            name="query_reservation_documents",
            description=(
                "Search user's uploaded PDFs/tickets/reservations/policies (RAG) for cancellation "
                "windows, arrival tolerances, or booking rules with verifiable source citations."
            ),
            parameters_json_schema={
                "type": "object",
                "properties": {
                    "question": {
                        "type": "string",
                        "description": "Specific question to look up in user reservation docs.",
                    },
                    "top_k": {
                        "type": "integer",
                        "description": "Number of chunks to retrieve (1 to 6).",
                    },
                },
                "required": ["question"],
            },
        ),
    )


class AgentToolExecutor:
    """Executes allowlisted read-only tools with PII redaction and telemetry (`RSEC-10`)."""

    def __init__(
        self,
        *,
        location_repo: LocationRepository,
        preference_repo: PreferenceRepository,
        plan_repo: PlanRepository,
        weather_provider: WeatherProvider,
        route_provider: RouteProvider,
        rag_retriever: HybridRagRetriever,
        pii_session: PIIRedactionSession,
    ) -> None:
        self._location_repo = location_repo
        self._preference_repo = preference_repo
        self._plan_repo = plan_repo
        self._weather_provider = weather_provider
        self._route_provider = route_provider
        self._rag_retriever = rag_retriever
        self._pii_session = pii_session

        self.invocations: list[ToolInvocationMetric] = []
        self._citations_by_chunk: dict[str, DocumentCitation] = {}
        self._warnings: list[str] = []

    @property
    def collected_citations(self) -> list[DocumentCitation]:
        """Return deduplicated document citations gathered across tool calls."""
        return list(self._citations_by_chunk.values())

    @property
    def collected_warnings(self) -> list[str]:
        """Return deduplicated degradation/connectivity warnings gathered across tool calls."""
        return list(self._warnings)

    def _add_warning(self, warning: str | None) -> None:
        if warning and warning not in self._warnings:
            self._warnings.append(warning)

    async def execute(self, tool_call: LLMToolCall) -> LLMToolResult:
        """Validate tool against allowlist & Pydantic schema, execute, and redact output."""
        started = time.perf_counter()
        if tool_call.name not in ALLOWED_AGENT_TOOLS:
            elapsed = round((time.perf_counter() - started) * 1000.0, 2)
            self.invocations.append(
                ToolInvocationMetric(
                    tool_name=tool_call.name,
                    latency_ms=elapsed,
                    succeeded=False,
                    degraded=False,
                )
            )
            raise UnauthorizedToolError(
                f"Tool '{tool_call.name}' is not permitted by the agent allowlist."
            )

        degraded = False
        try:
            if tool_call.name == "get_agenda_context":
                payload, degraded = await self._run_agenda_context(tool_call.arguments)
            elif tool_call.name == "get_weather_forecast":
                payload, degraded = await self._run_weather_forecast(tool_call.arguments)
            elif tool_call.name == "estimate_travel_route":
                payload, degraded = await self._run_travel_route(tool_call.arguments)
            else:
                payload, degraded = await self._run_rag_query(tool_call.arguments)

            elapsed = round((time.perf_counter() - started) * 1000.0, 2)
            self.invocations.append(
                ToolInvocationMetric(
                    tool_name=tool_call.name,
                    latency_ms=elapsed,
                    succeeded=True,
                    degraded=degraded,
                )
            )
            return LLMToolResult(
                call_id=tool_call.call_id,
                name=tool_call.name,
                result_json=json.dumps(payload, ensure_ascii=False),
                is_error=False,
            )
        except (ValidationError, ValueError, ExternalToolError) as exc:
            elapsed = round((time.perf_counter() - started) * 1000.0, 2)
            self.invocations.append(
                ToolInvocationMetric(
                    tool_name=tool_call.name,
                    latency_ms=elapsed,
                    succeeded=False,
                    degraded=False,
                )
            )
            safe_err = self._pii_session.redact(str(exc))[:300]
            return LLMToolResult(
                call_id=tool_call.call_id,
                name=tool_call.name,
                result_json=json.dumps({"error": safe_err}, ensure_ascii=False),
                is_error=True,
            )

    async def _run_agenda_context(
        self,
        raw_args: dict[str, Any],
    ) -> tuple[dict[str, Any], bool]:
        args = GetAgendaContextArgs.model_validate(raw_args)
        start_from = _parse_optional_iso(args.start_from_iso)
        end_until = _parse_optional_iso(args.end_until_iso)

        prefs = await self._preference_repo.get()
        locations = await self._location_repo.list_all()
        plans = await self._plan_repo.list_plans(
            start_from=start_from,
            end_until=end_until,
            status=args.status,
        )

        safe_plans: list[dict[str, Any]] = []
        for plan in plans[:25]:
            view = plan.to_llm_safe_view()
            if isinstance(view.get("notes"), str):
                view["notes"] = self._pii_session.redact(view["notes"])
            safe_plans.append(view)

        return (
            {
                "preferences": {
                    "preferred_mode": prefs.preferred_mode,
                    "arrival_buffer_minutes": prefs.arrival_buffer_minutes,
                    "max_rain_walk_minutes": prefs.max_rain_walk_minutes,
                    "rain_probability_threshold": prefs.rain_probability_threshold,
                    "avoid_tolls": prefs.avoid_tolls,
                },
                "saved_locations": [loc.to_llm_safe_view() for loc in locations],
                "plans": safe_plans,
            },
            False,
        )

    async def _run_weather_forecast(
        self,
        raw_args: dict[str, Any],
    ) -> tuple[dict[str, Any], bool]:
        args = GetWeatherForecastArgs.model_validate(raw_args)
        saved_loc = await self._location_repo.get_by_alias(args.location_alias)
        if saved_loc is None:
            return (
                {"error": f"Location alias '{args.location_alias}' is not registered."},
                False,
            )

        prefs = await self._preference_repo.get()
        target_dt = _parse_optional_iso(args.target_time_iso) or datetime.now(UTC)
        forecast = await self._weather_provider.get_forecast(
            saved_loc.coordinates,
            target_dt,
            window_hours=args.window_hours,
            rain_probability_threshold=prefs.rain_probability_threshold,
            location_alias=saved_loc.alias,
        )
        return (
            {
                "location_alias": saved_loc.alias,
                "target_time": forecast.target_time.isoformat(),
                "summary": {
                    "timestamp": forecast.summary_point.timestamp.isoformat(),
                    "temperature_c": forecast.summary_point.temperature_c,
                    "precipitation_probability": forecast.summary_point.precipitation_probability,
                    "precipitation_mm": forecast.summary_point.precipitation_mm,
                    "wind_speed_kmh": forecast.summary_point.wind_speed_kmh,
                    "is_rain_risk": forecast.summary_point.is_rain_risk,
                },
            },
            False,
        )

    async def _run_travel_route(
        self,
        raw_args: dict[str, Any],
    ) -> tuple[dict[str, Any], bool]:
        args = EstimateTravelRouteArgs.model_validate(raw_args)
        origin = await self._location_repo.get_by_alias(args.origin_alias)
        if origin is None:
            return (
                {"error": f"Origin alias '{args.origin_alias}' is not registered."},
                False,
            )
        destination = await self._location_repo.get_by_alias(args.destination_alias)
        if destination is None:
            return (
                {"error": f"Destination alias '{args.destination_alias}' is not registered."},
                False,
            )

        effective_mode = args.mode
        if effective_mode is None:
            prefs = await self._preference_repo.get()
            effective_mode = prefs.preferred_mode

        estimate = await self._route_provider.estimate_route(
            origin.coordinates,
            destination.coordinates,
            mode=effective_mode,
            origin_alias=origin.alias,
            destination_alias=destination.alias,
        )
        if estimate.degraded:
            self._add_warning(estimate.warning)

        return (
            {
                "origin_alias": estimate.origin_alias,
                "destination_alias": estimate.destination_alias,
                "mode": estimate.mode,
                "distance_km": estimate.distance_km,
                "duration_minutes": estimate.duration_minutes,
                "provider": estimate.provider,
                "degraded": estimate.degraded,
                "warning": estimate.warning,
            },
            estimate.degraded,
        )

    async def _run_rag_query(
        self,
        raw_args: dict[str, Any],
    ) -> tuple[dict[str, Any], bool]:
        args = QueryReservationDocumentsArgs.model_validate(raw_args)
        local_question = self._pii_session.restore(args.question)
        rag_answer = await self._rag_retriever.query(local_question, top_k=args.top_k)

        if rag_answer.degraded:
            self._add_warning(rag_answer.warning)

        fenced_citations: list[str] = []
        for cit in rag_answer.citations:
            self._citations_by_chunk[cit.chunk_id] = cit
            fenced_citations.append(
                wrap_untrusted_chunk(
                    chunk_id=cit.chunk_id,
                    filename=cit.filename,
                    page_number=cit.page_number,
                    redacted_text=self._pii_session.redact(cit.excerpt),
                )
            )

        return (
            {
                "found_in_documents": rag_answer.found_in_documents,
                "redacted_answer": self._pii_session.redact(rag_answer.answer),
                "fenced_evidence": fenced_citations,
                "degraded": rag_answer.degraded,
            },
            rag_answer.degraded,
        )
