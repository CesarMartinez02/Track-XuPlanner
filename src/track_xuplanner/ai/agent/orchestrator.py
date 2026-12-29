"""Bounded multi-step Mobility Agent Orchestrator, deterministic fallback, and HITL service."""

from __future__ import annotations

import json
import logging
import math
import re
import time
import uuid
from collections.abc import Sequence
from datetime import UTC, datetime, timedelta
from typing import Any

from pydantic import BaseModel, Field, ValidationError

from track_xuplanner.ai.agent.tools import (
    AgentToolExecutor,
    get_allowlisted_tool_definitions,
)
from track_xuplanner.ai.guardrails.injection_guard import sanitize_user_query
from track_xuplanner.ai.guardrails.pii_redactor import PIIRedactionSession
from track_xuplanner.ai.prompt_registry import PromptRegistry, get_default_prompt_registry
from track_xuplanner.ai.rag.retriever import HybridRagRetriever
from track_xuplanner.core.logging import get_trace_id
from track_xuplanner.core.observability import (
    ObservabilityRegistry,
    get_default_observability_registry,
)
from track_xuplanner.domain.models import (
    DEGRADED_AGENT_WARNING,
    AgentExecutionTrace,
    CopilotIntent,
    CopilotResponse,
    DisruptionType,
    DocumentCitation,
    MobilityOption,
    Plan,
    PlanActionProposal,
    ProposalActionKind,
    ProposalResolutionResult,
    ProposedPlanChanges,
    RouteEstimate,
    ToolInvocationMetric,
    TransportMode,
    WeatherForecast,
    ensure_utc,
)
from track_xuplanner.domain.ports import (
    ActionProposalRepository,
    EntityNotFoundError,
    ExternalToolError,
    LLMClient,
    LLMProviderError,
    LocationRepository,
    PlanRepository,
    PreferenceRepository,
    RouteProvider,
    TokenUsage,
    WeatherProvider,
    build_stateless_continuation_input,
    build_user_input_step,
)

logger = logging.getLogger(__name__)
_JSON_OBJECT_RE = re.compile(r"\{.*\}", re.DOTALL)
_DETERMINISTIC_PROMPT_VERSION = "deterministic_planner@v1"


class _LLMProposalDraft(BaseModel):
    plan_id: str
    action_kind: ProposalActionKind
    summary: str = Field(..., min_length=3, max_length=300)
    new_start_iso: str | None = None
    new_end_iso: str | None = None
    new_transport_mode: TransportMode | None = None
    cancel_plan: bool = False
    notes_append: str | None = Field(default=None, max_length=300)


class _LLMOptionDraft(BaseModel):
    title: str = Field(..., min_length=3, max_length=160)
    recommended_departure_iso: str | None = None
    transport_mode: TransportMode | None = None
    estimated_duration_minutes: float | None = Field(default=None, ge=0.0)
    pros: list[str] = Field(default_factory=list)
    cons: list[str] = Field(default_factory=list)
    detected_constraints: list[str] = Field(default_factory=list)
    proposed_plan_action: _LLMProposalDraft | None = None


class _AgentStructuredDraft(BaseModel):
    intent: CopilotIntent = "general_logistics"
    answer: str
    options: list[_LLMOptionDraft] = Field(default_factory=list)


def _try_parse_iso(raw: str | None) -> datetime | None:
    if not raw or not raw.strip():
        return None
    try:
        cleaned = raw.strip().replace("Z", "+00:00")
        return ensure_utc(datetime.fromisoformat(cleaned))
    except ValueError:
        return None


class MobilityAgentOrchestrator:
    """Coordinates tool-calling agent loops, keyless fallback planning, and HITL proposals."""

    def __init__(
        self,
        *,
        location_repo: LocationRepository,
        preference_repo: PreferenceRepository,
        plan_repo: PlanRepository,
        proposal_repo: ActionProposalRepository,
        weather_provider: WeatherProvider,
        route_provider: RouteProvider,
        rag_retriever: HybridRagRetriever,
        llm_client: LLMClient | None = None,
        prompt_registry: PromptRegistry | None = None,
        observability: ObservabilityRegistry | None = None,
        enable_pii_redaction: bool = True,
        max_tool_iterations: int = 4,
    ) -> None:
        if max_tool_iterations < 1 or max_tool_iterations > 10:
            raise ValueError("max_tool_iterations must be between 1 and 10.")

        self._location_repo = location_repo
        self._preference_repo = preference_repo
        self._plan_repo = plan_repo
        self._proposal_repo = proposal_repo
        self._weather_provider = weather_provider
        self._route_provider = route_provider
        self._rag_retriever = rag_retriever
        self._llm_client = llm_client
        self._prompt_registry = prompt_registry or get_default_prompt_registry()
        self._observability = observability or get_default_observability_registry()
        self._enable_pii_redaction = enable_pii_redaction
        self._max_tool_iterations = max_tool_iterations

    async def _create_pii_session(self) -> PIIRedactionSession:
        locations = await self._location_repo.list_all()
        known_addrs = [loc.address_private for loc in locations if loc.address_private]
        return PIIRedactionSession(
            enabled=self._enable_pii_redaction,
            known_addresses=known_addrs,
        )

    async def query(
        self,
        question: str,
        *,
        reference_time: datetime | None = None,
    ) -> CopilotResponse:
        """Handle a natural-language commute, agenda, or reservation question (`RF-09`)."""
        sanitized = sanitize_user_query(question)
        ref_utc = ensure_utc(reference_time) if reference_time else datetime.now(UTC)
        return await self._execute_copilot(
            clean_request=sanitized.clean_text,
            request_mode="query",
            disruption_type=None,
            affected_plan_id=None,
            delay_minutes=0,
            reference_time=ref_utc,
        )

    async def handle_disruption(
        self,
        *,
        disruption_type: DisruptionType,
        description: str,
        affected_plan_id: str | None = None,
        delay_minutes: int = 20,
        reference_time: datetime | None = None,
    ) -> CopilotResponse:
        """Analyze a real-time disruption and return 2 to 3 actionable options (`RF-10`)."""
        sanitized = sanitize_user_query(description)
        ref_utc = ensure_utc(reference_time) if reference_time else datetime.now(UTC)
        return await self._execute_copilot(
            clean_request=sanitized.clean_text,
            request_mode="disruption",
            disruption_type=disruption_type,
            affected_plan_id=affected_plan_id,
            delay_minutes=max(0, delay_minutes),
            reference_time=ref_utc,
        )

    async def resolve_action_proposal(
        self,
        proposal_id: str,
        *,
        approved: bool,
    ) -> ProposalResolutionResult:
        """Apply or discard a pending Human-in-the-Loop plan modification proposal (`RF-11`)."""
        existing = await self._proposal_repo.get_by_id(proposal_id)
        if existing is None:
            raise EntityNotFoundError(f"Action proposal '{proposal_id}' was not found.")

        if not approved:
            rejected = await self._proposal_repo.resolve(proposal_id, status="rejected")
            return ProposalResolutionResult(proposal=rejected, updated_plan=None)

        plan = await self._plan_repo.get_by_id(existing.plan_id)
        if plan is None:
            raise EntityNotFoundError(
                f"Target plan '{existing.plan_id}' for proposal '{proposal_id}' no longer exists."
            )

        updates: dict[str, Any] = {}
        changes = existing.changes
        if changes.start_at is not None:
            updates["start_at"] = changes.start_at
        if changes.end_at is not None:
            updates["end_at"] = changes.end_at
        if changes.transport_mode is not None:
            updates["transport_mode"] = changes.transport_mode
        if changes.status is not None:
            updates["status"] = changes.status
        if changes.notes_append:
            existing_notes = (plan.notes or "").strip()
            combined_notes = (
                f"{existing_notes}\n{changes.notes_append}".strip()
                if existing_notes
                else changes.notes_append
            )
            updates["notes"] = combined_notes[:1000]

        updated_plan = await self._plan_repo.update(plan.id, updates=updates) if updates else plan
        confirmed = await self._proposal_repo.resolve(proposal_id, status="confirmed")
        logger.info(
            "HITL proposal confirmed (proposal_id=%s, plan_id=%s, action=%s)",
            proposal_id,
            plan.id,
            confirmed.action_kind,
        )
        return ProposalResolutionResult(proposal=confirmed, updated_plan=updated_plan)

    async def _execute_copilot(
        self,
        *,
        clean_request: str,
        request_mode: str,
        disruption_type: DisruptionType | None,
        affected_plan_id: str | None,
        delay_minutes: int,
        reference_time: datetime,
    ) -> CopilotResponse:
        started = time.perf_counter()
        pii_session = await self._create_pii_session()

        if self._llm_client is None:
            return await self._run_deterministic_fallback(
                clean_request=clean_request,
                request_mode=request_mode,
                disruption_type=disruption_type,
                affected_plan_id=affected_plan_id,
                delay_minutes=delay_minutes,
                reference_time=reference_time,
                started_perf=started,
            )

        template = self._prompt_registry.get("mobility_agent", version="v1")
        redacted_request = pii_session.redact(clean_request)
        disruption_summary = (
            f"tipo={disruption_type}, plan_id={affected_plan_id or 'auto'}, "
            f"retraso_minutos={delay_minutes}"
            if request_mode == "disruption"
            else "ninguna"
        )

        user_prompt = template.render_user_prompt(
            current_time_iso=reference_time.isoformat(),
            request_mode=request_mode,
            disruption_context=disruption_summary,
            user_request=redacted_request,
        )
        system_instruction = template.render_system_instruction()

        executor = AgentToolExecutor(
            location_repo=self._location_repo,
            preference_repo=self._preference_repo,
            plan_repo=self._plan_repo,
            weather_provider=self._weather_provider,
            route_provider=self._route_provider,
            rag_retriever=self._rag_retriever,
            pii_session=pii_session,
        )
        tool_defs = get_allowlisted_tool_definitions()
        output_schema = _AgentStructuredDraft.model_json_schema()

        current_steps = [build_user_input_step(user_prompt)]
        input_toks = 0
        output_toks = 0
        thought_toks = 0
        total_tokens = 0
        steps_taken = 0

        try:
            final_text = ""
            for _iteration in range(self._max_tool_iterations):
                turn = await self._llm_client.run_interaction_turn(
                    current_steps,
                    tier=template.model_tier,
                    system_instruction=system_instruction,
                    tools=tool_defs,
                    response_json_schema=output_schema,
                    max_output_tokens=template.max_output_tokens,
                )
                steps_taken += 1
                input_toks += turn.usage.input_tokens
                output_toks += turn.usage.output_tokens
                thought_toks += turn.usage.thought_tokens
                total_tokens += turn.usage.total_tokens

                if not turn.has_tool_calls:
                    final_text = turn.text
                    break

                tool_results = [await executor.execute(tc) for tc in turn.tool_calls]
                current_steps = build_stateless_continuation_input(
                    current_steps,
                    turn,
                    tool_results,
                )
            else:
                # Reached max_tool_iterations: force final structured synthesis with tools disabled
                synthesis_turn = await self._llm_client.run_interaction_turn(
                    current_steps,
                    tier=template.model_tier,
                    system_instruction=system_instruction,
                    tools=None,
                    response_json_schema=output_schema,
                    max_output_tokens=template.max_output_tokens,
                )
                steps_taken += 1
                input_toks += synthesis_turn.usage.input_tokens
                output_toks += synthesis_turn.usage.output_tokens
                thought_toks += synthesis_turn.usage.thought_tokens
                total_tokens += synthesis_turn.usage.total_tokens
                final_text = synthesis_turn.text

            draft = self._parse_llm_draft(
                final_text=final_text,
                default_intent=(
                    "disruption_replan" if request_mode == "disruption" else "daily_planning"
                ),
            )
            options, proposals = await self._materialize_options_and_proposals(
                option_drafts=draft.options,
                pii_session=pii_session,
            )

            # Guarantee 2-3 actionable options on disruption even if model returned fewer (`RF-10`)
            if request_mode == "disruption" and len(options) < 2:
                fb_resp = await self._run_deterministic_fallback(
                    clean_request=clean_request,
                    request_mode=request_mode,
                    disruption_type=disruption_type,
                    affected_plan_id=affected_plan_id,
                    delay_minutes=delay_minutes,
                    reference_time=reference_time,
                    started_perf=started,
                )
                options = fb_resp.options
                proposals = fb_resp.pending_proposals

            elapsed_ms = round((time.perf_counter() - started) * 1000.0, 2)
            trace = AgentExecutionTrace(
                trace_id=get_trace_id(),
                prompt_version=template.prompt_id,
                tools_invoked=executor.invocations,
                steps_taken=max(1, steps_taken),
                total_tokens=total_tokens,
                total_latency_ms=elapsed_ms,
            )
            self._observability.record_agent_run(
                trace,
                degraded=False,
                token_usage=TokenUsage(
                    input_tokens=input_toks,
                    output_tokens=output_toks,
                    thought_tokens=thought_toks,
                    total_tokens=total_tokens,
                ),
            )
            logger.info(
                "Agent run completed (prompt=%s, steps=%d, tools=%d, tokens=%d, latency_ms=%.2f)",
                template.prompt_id,
                trace.steps_taken,
                len(trace.tools_invoked),
                total_tokens,
                elapsed_ms,
            )

            return CopilotResponse(
                intent=draft.intent,
                answer=pii_session.restore(draft.answer),
                options=options,
                citations=executor.collected_citations,
                pending_proposals=proposals,
                warnings=executor.collected_warnings,
                degraded=False,
                trace=trace,
            )
        except LLMProviderError as exc:
            logger.warning(
                "Gemini orchestrator call failed (status=%s); activating deterministic planner.",
                exc.status_code,
            )
            return await self._run_deterministic_fallback(
                clean_request=clean_request,
                request_mode=request_mode,
                disruption_type=disruption_type,
                affected_plan_id=affected_plan_id,
                delay_minutes=delay_minutes,
                reference_time=reference_time,
                started_perf=started,
            )

    @staticmethod
    def _parse_llm_draft(
        *,
        final_text: str,
        default_intent: CopilotIntent,
    ) -> _AgentStructuredDraft:
        cleaned = final_text.strip()
        match = _JSON_OBJECT_RE.search(cleaned)
        if match:
            try:
                raw = json.loads(match.group(0))
                return _AgentStructuredDraft.model_validate(raw)
            except (json.JSONDecodeError, ValidationError):
                pass
        return _AgentStructuredDraft(
            intent=default_intent,
            answer=cleaned or "No se pudo sintetizar una recomendación estructurada.",
            options=[],
        )

    async def _materialize_options_and_proposals(
        self,
        *,
        option_drafts: Sequence[_LLMOptionDraft],
        pii_session: PIIRedactionSession,
    ) -> tuple[list[MobilityOption], list[PlanActionProposal]]:
        options: list[MobilityOption] = []
        proposals: list[PlanActionProposal] = []
        now = datetime.now(UTC)

        for idx, draft in enumerate(option_drafts[:3], start=1):
            proposal_id: str | None = None
            prop_draft = draft.proposed_plan_action
            if prop_draft is not None:
                target_plan = await self._plan_repo.get_by_id(prop_draft.plan_id)
                if target_plan is not None:
                    changes = ProposedPlanChanges(
                        start_at=_try_parse_iso(prop_draft.new_start_iso),
                        end_at=_try_parse_iso(prop_draft.new_end_iso),
                        transport_mode=prop_draft.new_transport_mode,
                        status="cancelled" if prop_draft.cancel_plan else None,
                        notes_append=(
                            pii_session.restore(prop_draft.notes_append)
                            if prop_draft.notes_append
                            else None
                        ),
                    )
                    proposal = PlanActionProposal(
                        id=str(uuid.uuid4()),
                        plan_id=target_plan.id,
                        action_kind=prop_draft.action_kind,
                        summary=pii_session.restore(prop_draft.summary),
                        changes=changes,
                        status="pending",
                        created_at=now,
                    )
                    await self._proposal_repo.create(proposal)
                    proposals.append(proposal)
                    proposal_id = proposal.id

            options.append(
                MobilityOption(
                    option_id=f"opt-{idx}",
                    title=pii_session.restore(draft.title),
                    recommended_departure_at=_try_parse_iso(draft.recommended_departure_iso),
                    transport_mode=draft.transport_mode,
                    estimated_duration_minutes=draft.estimated_duration_minutes,
                    pros=[pii_session.restore(p) for p in draft.pros],
                    cons=[pii_session.restore(c) for c in draft.cons],
                    detected_constraints=[
                        pii_session.restore(dc) for dc in draft.detected_constraints
                    ],
                    proposal_id=proposal_id,
                )
            )

        return options, proposals

    async def _run_deterministic_fallback(
        self,
        *,
        clean_request: str,
        request_mode: str,
        disruption_type: DisruptionType | None,
        affected_plan_id: str | None,
        delay_minutes: int,
        reference_time: datetime,
        started_perf: float,
    ) -> CopilotResponse:
        """Keyless / offline resilient planner combining DB, weather, routing, and BM25 RAG."""
        metrics: list[ToolInvocationMetric] = []
        warnings: list[str] = [DEGRADED_AGENT_WARNING]
        citations: list[DocumentCitation] = []

        t0 = time.perf_counter()
        prefs = await self._preference_repo.get()
        locations = await self._location_repo.list_all()
        loc_by_key = {loc.alias.casefold(): loc for loc in locations}

        target_plan: Plan | None = None
        if affected_plan_id:
            target_plan = await self._plan_repo.get_by_id(affected_plan_id)
        if target_plan is None:
            scheduled = await self._plan_repo.list_plans(status="scheduled")
            upcoming = [p for p in scheduled if p.end_at >= reference_time]
            target_plan = upcoming[0] if upcoming else (scheduled[0] if scheduled else None)

        metrics.append(
            ToolInvocationMetric(
                tool_name="get_agenda_context",
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                succeeded=True,
                degraded=False,
            )
        )

        # Query local RAG vault for reservation rules/citations matching query or plan
        t_rag = time.perf_counter()
        rag_query_text = (
            f"{clean_request} {target_plan.title} {target_plan.destination_alias}"
            if target_plan is not None
            else clean_request
        )
        rag_result = await self._rag_retriever.query(rag_query_text, top_k=3)
        metrics.append(
            ToolInvocationMetric(
                tool_name="query_reservation_documents",
                latency_ms=round((time.perf_counter() - t_rag) * 1000.0, 2),
                succeeded=True,
                degraded=rag_result.degraded,
            )
        )
        if rag_result.found_in_documents:
            citations.extend(rag_result.citations)

        forecast: WeatherForecast | None = None
        primary_route: RouteEstimate | None = None
        sheltered_route: RouteEstimate | None = None

        if target_plan is not None:
            dest_loc = loc_by_key.get(target_plan.destination_alias.casefold())
            orig_loc = (
                loc_by_key.get(target_plan.origin_alias.casefold())
                if target_plan.origin_alias
                else (locations[0] if locations else None)
            )

            if dest_loc is not None:
                tw = time.perf_counter()
                try:
                    forecast = await self._weather_provider.get_forecast(
                        dest_loc.coordinates,
                        target_plan.start_at,
                        window_hours=3,
                        rain_probability_threshold=prefs.rain_probability_threshold,
                        location_alias=dest_loc.alias,
                    )
                    metrics.append(
                        ToolInvocationMetric(
                            tool_name="get_weather_forecast",
                            latency_ms=round((time.perf_counter() - tw) * 1000.0, 2),
                            succeeded=True,
                            degraded=False,
                        )
                    )
                except ExternalToolError:
                    metrics.append(
                        ToolInvocationMetric(
                            tool_name="get_weather_forecast",
                            latency_ms=round((time.perf_counter() - tw) * 1000.0, 2),
                            succeeded=False,
                            degraded=True,
                        )
                    )

            if orig_loc is not None and dest_loc is not None and orig_loc.id != dest_loc.id:
                base_mode: TransportMode = target_plan.transport_mode or prefs.preferred_mode
                tr1 = time.perf_counter()
                try:
                    primary_route = await self._route_provider.estimate_route(
                        orig_loc.coordinates,
                        dest_loc.coordinates,
                        mode=base_mode,
                        origin_alias=orig_loc.alias,
                        destination_alias=dest_loc.alias,
                    )
                    if (
                        primary_route.degraded
                        and primary_route.warning
                        and primary_route.warning not in warnings
                    ):
                        warnings.append(primary_route.warning)
                    metrics.append(
                        ToolInvocationMetric(
                            tool_name="estimate_travel_route",
                            latency_ms=round((time.perf_counter() - tr1) * 1000.0, 2),
                            succeeded=True,
                            degraded=primary_route.degraded,
                        )
                    )
                except ExternalToolError:
                    metrics.append(
                        ToolInvocationMetric(
                            tool_name="estimate_travel_route",
                            latency_ms=round((time.perf_counter() - tr1) * 1000.0, 2),
                            succeeded=False,
                            degraded=True,
                        )
                    )

                alt_mode: TransportMode = "driving" if base_mode != "driving" else "transit"
                try:
                    sheltered_route = await self._route_provider.estimate_route(
                        orig_loc.coordinates,
                        dest_loc.coordinates,
                        mode=alt_mode,
                        origin_alias=orig_loc.alias,
                        destination_alias=dest_loc.alias,
                    )
                except ExternalToolError:
                    sheltered_route = None

        options, proposals, summary_text, intent = await self._build_fallback_decision(
            clean_request=clean_request,
            request_mode=request_mode,
            disruption_type=disruption_type,
            delay_minutes=delay_minutes,
            target_plan=target_plan,
            preferred_mode=prefs.preferred_mode,
            arrival_buffer_minutes=prefs.arrival_buffer_minutes,
            max_rain_walk_minutes=prefs.max_rain_walk_minutes,
            forecast=forecast,
            primary_route=primary_route,
            sheltered_route=sheltered_route,
            rag_found=rag_result.found_in_documents,
            rag_answer_text=rag_result.answer,
        )

        elapsed_ms = round((time.perf_counter() - started_perf) * 1000.0, 2)
        trace = AgentExecutionTrace(
            trace_id=get_trace_id(),
            prompt_version=_DETERMINISTIC_PROMPT_VERSION,
            tools_invoked=metrics,
            steps_taken=1,
            total_tokens=0,
            total_latency_ms=elapsed_ms,
        )
        self._observability.record_agent_run(trace, degraded=True)

        return CopilotResponse(
            intent=intent,
            answer=summary_text,
            options=options,
            citations=citations,
            pending_proposals=proposals,
            warnings=warnings,
            degraded=True,
            trace=trace,
        )

    async def _build_fallback_decision(
        self,
        *,
        clean_request: str,
        request_mode: str,
        disruption_type: DisruptionType | None,
        delay_minutes: int,
        target_plan: Plan | None,
        preferred_mode: TransportMode,
        arrival_buffer_minutes: int,
        max_rain_walk_minutes: int,
        forecast: WeatherForecast | None,
        primary_route: RouteEstimate | None,
        sheltered_route: RouteEstimate | None,
        rag_found: bool,
        rag_answer_text: str,
    ) -> tuple[list[MobilityOption], list[PlanActionProposal], str, CopilotIntent]:
        now = datetime.now(UTC)
        options: list[MobilityOption] = []
        proposals: list[PlanActionProposal] = []

        is_rain = bool(
            (forecast and forecast.summary_point.is_rain_risk) or disruption_type == "rain"
        )
        base_duration = primary_route.duration_minutes if primary_route else 25.0
        alt_duration = (
            sheltered_route.duration_minutes if sheltered_route else max(12.0, base_duration * 0.8)
        )
        base_mode: TransportMode = (
            primary_route.mode
            if primary_route
            else (
                target_plan.transport_mode
                if target_plan and target_plan.transport_mode
                else preferred_mode
            )
        )
        alt_mode: TransportMode = (
            sheltered_route.mode
            if sheltered_route
            else ("driving" if base_mode != "driving" else "transit")
        )

        constraints: list[str] = []
        if is_rain:
            prob = forecast.summary_point.precipitation_probability if forecast else 75
            constraints.append(
                f"Riesgo de lluvia detectado ({prob}%); límite personal de caminata bajo lluvia: "
                f"{max_rain_walk_minutes} min."
            )
        if delay_minutes > 0 and request_mode == "disruption":
            constraints.append(f"Disrupción con impacto estimado de {delay_minutes} minutos.")
        if rag_found:
            constraints.append("Política verificada en documentos de tu bóveda RAG.")
        else:
            constraints.append("Política de cancelación/tolerancia: no consta en tus documentos.")

        if request_mode != "disruption":
            if target_plan is None:
                if rag_found:
                    return ([], [], rag_answer_text, "document_qa")
                return (
                    [],
                    [],
                    "No tienes planes activos programados en la agenda y la consulta "
                    "no consta en tus documentos.",
                    "general_logistics",
                )

            extra_rain_margin = 10 if is_rain else 0
            total_lead = math.ceil(base_duration) + arrival_buffer_minutes + extra_rain_margin
            rec_dep = target_plan.start_at - timedelta(minutes=total_lead)
            opt1 = MobilityOption(
                option_id="opt-1",
                title=f"Salida puntual hacia {target_plan.destination_alias} ({base_mode})",
                recommended_departure_at=rec_dep,
                transport_mode=base_mode,
                estimated_duration_minutes=base_duration,
                pros=[f"Incluye margen personal de {arrival_buffer_minutes} min."],
                cons=["Mayor exposición si empeora el clima."]
                if is_rain
                else ["Sin margen extra."],
                detected_constraints=constraints,
            )
            options.append(opt1)
            answer = (
                f"Para llegar a '{target_plan.title}' en {target_plan.destination_alias} "
                f"({target_plan.start_at.strftime('%H:%M')} UTC), te recomiendo salir a las "
                f"{rec_dep.strftime('%H:%M')} UTC en modo {base_mode} "
                f"(traslado estimado: {base_duration:.1f} min)."
            )
            if rag_found:
                answer = f"{answer}\n\nRespaldo documental: {rag_answer_text}"
            return (options, proposals, answer, "daily_planning")

        # Disruption mode (`RF-10`): generate 3 structured actionable options + HITL proposals
        shift_mins = max(15, delay_minutes)
        dep_opt1: datetime | None = None
        prop1_id: str | None = None
        prop2_id: str | None = None
        prop3_id: str | None = None

        if target_plan is not None:
            lead_alt = math.ceil(alt_duration) + arrival_buffer_minutes + (8 if is_rain else 0)
            dep_opt1 = target_plan.start_at - timedelta(minutes=lead_alt)

            prop1 = PlanActionProposal(
                id=str(uuid.uuid4()),
                plan_id=target_plan.id,
                action_kind="change_transport_mode",
                summary=(
                    f"Cambiar modo de transporte de '{target_plan.title}' a '{alt_mode}' "
                    "por disrupción."
                ),
                changes=ProposedPlanChanges(
                    transport_mode=alt_mode,
                    notes_append=f"[Copiloto] Modo ajustado a {alt_mode} ante disrupción.",
                ),
                status="pending",
                created_at=now,
            )
            await self._proposal_repo.create(prop1)
            proposals.append(prop1)
            prop1_id = prop1.id

            new_start = target_plan.start_at + timedelta(minutes=shift_mins)
            new_end = target_plan.end_at + timedelta(minutes=shift_mins)
            prop2 = PlanActionProposal(
                id=str(uuid.uuid4()),
                plan_id=target_plan.id,
                action_kind="reschedule_plan",
                summary=(
                    f"Reprogramar '{target_plan.title}' +{shift_mins} min "
                    f"(nuevo inicio {new_start.strftime('%H:%M')} UTC)."
                ),
                changes=ProposedPlanChanges(
                    start_at=new_start,
                    end_at=new_end,
                    notes_append=f"[Copiloto] Reprogramado +{shift_mins} min tras confirmación.",
                ),
                status="pending",
                created_at=now,
            )
            await self._proposal_repo.create(prop2)
            proposals.append(prop2)
            prop2_id = prop2.id

            prop3 = PlanActionProposal(
                id=str(uuid.uuid4()),
                plan_id=target_plan.id,
                action_kind="cancel_plan",
                summary=f"Cancelar '{target_plan.title}' previa verificación de política.",
                changes=ProposedPlanChanges(
                    status="cancelled",
                    notes_append="[Copiloto] Cancelado con confirmación explícita del usuario.",
                ),
                status="pending",
                created_at=now,
            )
            await self._proposal_repo.create(prop3)
            proposals.append(prop3)
            prop3_id = prop3.id

        options = [
            MobilityOption(
                option_id="opt-1",
                title=f"Mantener horario cambiando a transporte protegido ({alt_mode})",
                recommended_departure_at=dep_opt1,
                transport_mode=alt_mode,
                estimated_duration_minutes=alt_duration,
                pros=[
                    "Conserva la hora original del compromiso.",
                    "Reduce caminata expuesta bajo lluvia o tráfico.",
                ],
                cons=["Posible mayor costo o demanda de vehículos."],
                detected_constraints=constraints,
                proposal_id=prop1_id,
            ),
            MobilityOption(
                option_id="opt-2",
                title=f"Reprogramar el plan +{shift_mins} minutos manteniendo modo {base_mode}",
                recommended_departure_at=(
                    (
                        target_plan.start_at
                        + timedelta(
                            minutes=shift_mins - math.ceil(base_duration) - arrival_buffer_minutes
                        )
                    )
                    if target_plan is not None
                    else None
                ),
                transport_mode=base_mode,
                estimated_duration_minutes=base_duration,
                pros=[
                    "Absorbe el retraso sin prisas ni cambio de medio de transporte.",
                ],
                cons=["Requiere avisar o validar ventana de tolerancia del destino."],
                detected_constraints=constraints,
                proposal_id=prop2_id,
            ),
            MobilityOption(
                option_id="opt-3",
                title="Cancelar o posponer revisando política documental de reserva",
                recommended_departure_at=None,
                transport_mode=None,
                estimated_duration_minutes=0.0,
                pros=["Evita traslado riesgoso o llegada fuera de la ventana admitida."],
                cons=["Sujeto a condiciones o penalización según política de cancelación."],
                detected_constraints=constraints,
                proposal_id=prop3_id,
            ),
        ]

        plan_label = f" para '{target_plan.title}'" if target_plan else ""
        doc_note = (
            f" Regla documental detectada: {rag_answer_text}"
            if rag_found
            else " Nota documental: no consta en tus documentos una póliza específica."
        )
        summary = (
            f"Se analizaron condiciones ante disrupción "
            f"({disruption_type or 'other'}){plan_label}. "
            f"Se generaron 3 opciones accionables. Ningún cambio se ha aplicado a tu agenda; "
            f"confirma el `proposal_id` elegido para ejecutarlo.{doc_note}"
        )
        _ = clean_request
        return (options, proposals, summary, "disruption_replan")
