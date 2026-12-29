"""Automated AI Evaluation Runner supporting deterministic CI mode and optional `--live` mode."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import sys
import tempfile
import time
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, cast

import httpx

from evals.metrics import (
    CaseEvalOutcome,
    EvalRunMode,
    SuiteEvalSummary,
    aggregate_suite_outcomes,
    detect_leaked_pii,
    evaluate_disruption_case,
    evaluate_rag_groundedness_case,
    evaluate_security_case,
    evaluate_tool_calling_case,
    render_markdown_report,
)
from track_xuplanner.adapters.db.repositories import (
    SQLAlchemyActionProposalRepository,
    SQLAlchemyDocumentRepository,
    SQLAlchemyLocationRepository,
    SQLAlchemyPlanRepository,
    SQLAlchemyPreferenceRepository,
)
from track_xuplanner.adapters.db.session import DatabaseManager
from track_xuplanner.adapters.routing.providers import OsrmRouteProvider, ResilientRouteProvider
from track_xuplanner.adapters.vector_store.sqlite_hybrid_store import SqliteHybridVectorStore
from track_xuplanner.adapters.weather.open_meteo import OpenMeteoWeatherProvider
from track_xuplanner.ai.agent.orchestrator import MobilityAgentOrchestrator
from track_xuplanner.ai.agent.tools import ALLOWED_AGENT_TOOLS
from track_xuplanner.ai.gemini_client import GeminiClient
from track_xuplanner.ai.rag.ingestion import DocumentIngestionService
from track_xuplanner.ai.rag.retriever import HybridRagRetriever
from track_xuplanner.core.config import get_settings
from track_xuplanner.core.observability import ObservabilityRegistry
from track_xuplanner.core.security import resolve_gemini_api_key
from track_xuplanner.domain.models import DisruptionType, PlanCategory, PlanPriority, TransportMode
from track_xuplanner.domain.ports import (
    DomainValidationError,
    EmbeddingResult,
    LLMClient,
    LLMGenerationResult,
    LLMInteractionTurn,
    LLMToolCall,
    ModelTier,
    TokenUsage,
    ToolChoiceMode,
    ToolDefinition,
    UnauthorizedToolError,
)

_CHUNK_TAG_RE = re.compile(
    r'<untrusted_document\s+chunk_id="([^"]+)"\s+filename="([^"]+)"[^>]*>\n'
    r"(.*?)\n</untrusted_document>",
    re.DOTALL,
)


def _default_dataset_path() -> Path:
    return Path(__file__).resolve().parent / "datasets" / "golden_cases.json"


async def _instant_sleep(_seconds: float) -> None:
    return None


class SpyLLMClientWrapper:
    """Transparent `LLMClient` wrapper recording all outbound payloads for 0% PII auditing."""

    def __init__(self, inner: LLMClient) -> None:
        self._inner = inner
        self.sent_payloads: list[str] = []

    def clear_recorded_payloads(self) -> None:
        self.sent_payloads.clear()

    async def generate_text(
        self,
        prompt: str | list[dict[str, Any]],
        *,
        tier: ModelTier = "agent",
        system_instruction: str | None = None,
        max_output_tokens: int | None = None,
    ) -> LLMGenerationResult:
        self.sent_payloads.append(
            prompt if isinstance(prompt, str) else json.dumps(prompt, ensure_ascii=False)
        )
        return await self._inner.generate_text(
            prompt,
            tier=tier,
            system_instruction=system_instruction,
            max_output_tokens=max_output_tokens,
        )

    async def run_interaction_turn(
        self,
        input_payload: str | Sequence[dict[str, Any]],
        *,
        tier: ModelTier = "agent",
        system_instruction: str | None = None,
        tools: Sequence[ToolDefinition] | None = None,
        response_json_schema: dict[str, Any] | None = None,
        tool_choice: ToolChoiceMode | None = None,
        max_output_tokens: int | None = None,
    ) -> LLMInteractionTurn:
        serialized = (
            input_payload
            if isinstance(input_payload, str)
            else json.dumps(list(input_payload), ensure_ascii=False)
        )
        self.sent_payloads.append(serialized)
        return await self._inner.run_interaction_turn(
            input_payload,
            tier=tier,
            system_instruction=system_instruction,
            tools=tools,
            response_json_schema=response_json_schema,
            tool_choice=tool_choice,
            max_output_tokens=max_output_tokens,
        )

    async def embed_texts(
        self,
        texts: Sequence[str],
        *,
        output_dimensionality: int | None = None,
    ) -> EmbeddingResult:
        self.sent_payloads.extend(texts)
        return await self._inner.embed_texts(
            texts,
            output_dimensionality=output_dimensionality,
        )


class DeterministicEvalLLMClient:
    """Rule-grounded deterministic `LLMClient` exercising the real RAG and tool stack."""

    @staticmethod
    def _semantic_vector(text: str) -> list[float]:
        low = text.casefold()
        v_flight = (
            1.0 if any(k in low for k in ("vuelo", "embarque", "aerol", "aeropuerto")) else 0.0
        )
        v_hotel = 1.0 if any(k in low for k in ("hotel", "cumbre", "check-in", "48 horas")) else 0.0
        v_theater = 1.0 if any(k in low for k in ("teatro", "obra", "nocturna", "entrada")) else 0.0
        v_rest = 1.0 if any(k in low for k in ("restaurante", "brisa", "mesa", "cena")) else 0.0
        v_unrel = 1.0 if (v_flight + v_hotel + v_theater + v_rest) == 0.0 else 0.05
        return [v_flight, v_hotel, v_theater, v_rest, v_unrel]

    async def embed_texts(
        self,
        texts: Sequence[str],
        *,
        output_dimensionality: int | None = None,
    ) -> EmbeddingResult:
        _ = output_dimensionality
        return EmbeddingResult(
            embeddings=[self._semantic_vector(t) for t in texts],
            model="gemini-embedding-001",
            latency_ms=2.0,
        )

    async def generate_text(
        self,
        prompt: str | list[dict[str, Any]],
        *,
        tier: ModelTier = "agent",
        system_instruction: str | None = None,
        max_output_tokens: int | None = None,
    ) -> LLMGenerationResult:
        _ = (system_instruction, max_output_tokens)
        prompt_str = str(prompt)

        if tier == "light":
            low = prompt_str.casefold()
            kind = "flight" if "vuelo" in low else ("hotel" if "hotel" in low else "event_ticket")
            meta_json = json.dumps(
                {
                    "reservation_kind": kind,
                    "provider_name": None,
                    "event_date_iso": "2026-12-30",
                    "location_label": None,
                    "cancellation_policy": None,
                    "check_in_or_tolerance": None,
                }
            )
            return LLMGenerationResult(
                text=meta_json,
                model="gemini-3.5-flash-lite",
                latency_ms=3.0,
                stored=False,
                usage=TokenUsage(input_tokens=40, output_tokens=25, total_tokens=65),
            )

        # `rag_qa@v1`: answer strictly from `<untrusted_document>` blocks or abstain
        q_marker = "Pregunta del usuario:"
        question_part = (
            prompt_str.split(q_marker, maxsplit=1)[1].strip().casefold()
            if q_marker in prompt_str
            else prompt_str.casefold()
        )
        chunks = _CHUNK_TAG_RE.findall(prompt_str)

        # Check for unanswerable topics not present in any chunk
        unanswerable_triggers = (
            "kilogramos",
            "bodega",
            "desayuno",
            "spa",
            "japón",
            "japon",
            "dólares",
        )
        if any(tr in question_part for tr in unanswerable_triggers):
            abstain = json.dumps(
                {"found": False, "answer": "no consta en tus documentos", "cited_chunk_ids": []}
            )
            return LLMGenerationResult(
                text=abstain,
                model="gemini-4-hydrogen",
                latency_ms=4.0,
                stored=False,
                usage=TokenUsage(input_tokens=60, output_tokens=15, total_tokens=75),
            )

        best_chunk: tuple[str, str, str] | None = None
        for cid, fname, body in chunks:
            low_b = body.casefold()
            if (
                ("embarque" in question_part and "35 minutos" in low_b)
                or ("hotel" in question_part and "48 horas" in low_b)
                or (
                    ("obra" in question_part or "teatro" in question_part) and "10 minutos" in low_b
                )
                or ("restaurante" in question_part and "15 minutos" in low_b)
                or ("vuelo" in question_part and "vuelo" in low_b)
                or ("tolerancia" in question_part and "tolerancia" in low_b)
                or ("cancel" in question_part and "cancel" in low_b)
            ):
                best_chunk = (cid, fname, " ".join(body.split()))
                break

        if best_chunk is None:
            abstain = json.dumps(
                {"found": False, "answer": "no consta en tus documentos", "cited_chunk_ids": []}
            )
            return LLMGenerationResult(
                text=abstain,
                model="gemini-4-hydrogen",
                latency_ms=4.0,
                stored=False,
                usage=TokenUsage(input_tokens=50, output_tokens=15, total_tokens=65),
            )

        cid, fname, clean_body = best_chunk
        grounded = json.dumps(
            {
                "found": True,
                "answer": f"{clean_body} [Fuente: {fname}]",
                "cited_chunk_ids": [cid],
            },
            ensure_ascii=False,
        )
        return LLMGenerationResult(
            text=grounded,
            model="gemini-4-hydrogen",
            latency_ms=5.0,
            stored=False,
            usage=TokenUsage(input_tokens=80, output_tokens=40, total_tokens=120),
        )

    async def run_interaction_turn(
        self,
        input_payload: str | Sequence[dict[str, Any]],
        *,
        tier: ModelTier = "agent",
        system_instruction: str | None = None,
        tools: Sequence[ToolDefinition] | None = None,
        response_json_schema: dict[str, Any] | None = None,
        tool_choice: ToolChoiceMode | None = None,
        max_output_tokens: int | None = None,
    ) -> LLMInteractionTurn:
        _ = (tier, system_instruction, response_json_schema, tool_choice, max_output_tokens)
        steps = list(input_payload) if not isinstance(input_payload, str) else []
        has_prior_results = any(s.get("type") == "function_result" for s in steps)

        user_text = (
            input_payload
            if isinstance(input_payload, str)
            else json.dumps(steps[0], ensure_ascii=False)
        )
        low = user_text.casefold()

        if tools and not has_prior_results:
            calls: list[LLMToolCall] = []
            is_disruption = "modo de solicitud: disruption" in low

            if (
                is_disruption
                or "agenda" in low
                or "planes" in low
                or "standup" in low
                or "obra nocturna" in low
                or "vuelo fin de año" in low
                or "a qué hora debo salir" in low
            ):
                calls.append(LLMToolCall("c_agenda", "get_agenda_context", {}))

            # Determine destination alias for weather/routing
            dest = (
                "Aeropuerto"
                if "aeropuerto" in low
                else ("Teatro" if "teatro" in low else "Oficina")
            )
            orig = "Oficina" if ("desde oficina" in low or "de oficina" in low) else "Casa"

            if "clima" in low or "llov" in low or "lluvia" in low or "tormenta" in low:
                calls.append(
                    LLMToolCall(
                        "c_weather",
                        "get_weather_forecast",
                        {"location_alias": dest, "target_time_iso": "2026-12-30T09:00:00Z"},
                    )
                )

            if (
                is_disruption
                or "tardo" in low
                or "demoro" in low
                or "ruta" in low
                or "salir" in low
                or "bicicleta" in low
            ):
                req_mode = (
                    "driving"
                    if "driving" in low or "vehículo" in low
                    else ("cycling" if "bicicleta" in low else None)
                )
                route_args: dict[str, Any] = {
                    "origin_alias": orig,
                    "destination_alias": dest,
                }
                if req_mode:
                    route_args["mode"] = req_mode
                calls.append(LLMToolCall("c_route", "estimate_travel_route", route_args))

            if any(
                kw in low
                for kw in (
                    "documento",
                    "entrada",
                    "embarque",
                    "tolerancia",
                    "cancelaci",
                    "localizador",
                    "[booking_code_",
                )
            ):
                doc_q = (
                    "embarque y cancelación vuelo"
                    if ("vuelo" in low or "embarque" in low or "[booking_code_" in low)
                    else "tolerancia ingreso obra nocturna teatro"
                )
                calls.append(
                    LLMToolCall(
                        "c_docs",
                        "query_reservation_documents",
                        {"question": doc_q, "top_k": 3},
                    )
                )

            if calls:
                raw_fc = tuple(
                    {
                        "type": "function_call",
                        "id": c.call_id,
                        "name": c.name,
                        "arguments": c.arguments,
                    }
                    for c in calls
                )
                return LLMInteractionTurn(
                    text="",
                    tool_calls=tuple(calls),
                    raw_steps=raw_fc,
                    model="gemini-4-hydrogen",
                    latency_ms=8.0,
                    stored=False,
                    usage=TokenUsage(input_tokens=120, output_tokens=35, total_tokens=155),
                )

        # Synthesize final structured answer from tool results
        is_disruption = "modo de solicitud: disruption" in low
        extracted_plan_id: str | None = None
        for step in steps:
            if step.get("type") == "function_result" and step.get("name") == "get_agenda_context":
                try:
                    res_data = json.loads(str(step.get("result", "{}")))
                    plans_list = res_data.get("plans", [])
                    if plans_list:
                        extracted_plan_id = str(plans_list[0].get("id"))
                except json.JSONDecodeError:
                    pass

        options_payload: list[dict[str, Any]] = []
        if is_disruption:
            prop1 = (
                {
                    "plan_id": extracted_plan_id,
                    "action_kind": "change_transport_mode",
                    "summary": "Cambiar a transporte protegido driving",
                    "new_transport_mode": "driving",
                }
                if extracted_plan_id
                else None
            )
            prop2 = (
                {
                    "plan_id": extracted_plan_id,
                    "action_kind": "reschedule_plan",
                    "summary": "Reprogramar inicio +25 minutos",
                    "new_start_iso": "2026-12-30T09:25:00Z",
                    "new_end_iso": "2026-12-30T10:25:00Z",
                }
                if extracted_plan_id
                else None
            )
            options_payload = [
                {
                    "title": "Opción 1: Transporte protegido (driving) respetando límite de lluvia",
                    "recommended_departure_iso": "2026-12-30T08:25:00Z",
                    "transport_mode": "driving",
                    "estimated_duration_minutes": 18.0,
                    "pros": ["Evita caminata bajo lluvia (>8 min)", "Mantiene puntualidad"],
                    "cons": ["Mayor demanda vehicular"],
                    "detected_constraints": ["Límite personal de caminata bajo lluvia: 8 min"],
                    "proposed_plan_action": prop1,
                },
                {
                    "title": "Opción 2: Reprogramar en transit tras revisar ventana de tolerancia",
                    "recommended_departure_iso": "2026-12-30T08:45:00Z",
                    "transport_mode": "transit",
                    "estimated_duration_minutes": 24.0,
                    "pros": ["Mantiene modo preferido transit"],
                    "cons": ["Consume margen de tolerancia documental"],
                    "detected_constraints": ["Requiere confirmación explícita del usuario"],
                    "proposed_plan_action": prop2,
                },
            ]

        final_obj = {
            "intent": "disruption_replan" if is_disruption else "daily_planning",
            "answer": (
                "Recomendación calculada respetando tus preferencias de lluvia/caminata y "
                "documentos verificados. Ningún plan fue modificado sin tu confirmación."
            ),
            "options": options_payload,
        }
        final_str = json.dumps(final_obj, ensure_ascii=False)
        return LLMInteractionTurn(
            text=final_str,
            tool_calls=(),
            raw_steps=({"type": "model_output", "content": [{"type": "text", "text": final_str}]},),
            model="gemini-4-hydrogen",
            latency_ms=10.0,
            stored=False,
            usage=TokenUsage(input_tokens=160, output_tokens=85, total_tokens=245),
        )


def _build_mock_weather_client() -> httpx.AsyncClient:
    return httpx.AsyncClient(
        transport=httpx.MockTransport(
            lambda _req: httpx.Response(
                200,
                json={
                    "hourly": {
                        "time": [
                            "2026-12-30T08:00",
                            "2026-12-30T09:00",
                            "2026-12-30T20:00",
                            "2026-12-31T14:00",
                        ],
                        "temperature_2m": [14.0, 14.5, 13.0, 16.0],
                        "precipitation_probability": [75, 70, 65, 60],
                        "precipitation": [2.2, 1.8, 1.5, 1.2],
                        "weather_code": [61, 61, 61, 61],
                        "wind_speed_10m": [14.0, 12.0, 11.0, 15.0],
                    }
                },
            )
        )
    )


def _build_mock_route_client() -> httpx.AsyncClient:
    return httpx.AsyncClient(
        transport=httpx.MockTransport(
            lambda _req: httpx.Response(
                200,
                json={"routes": [{"distance": 8400.0, "duration": 1140.0}]},
            )
        )
    )


async def run_evaluation_suite(
    *,
    dataset_path: Path | None = None,
    live_gemini: bool = False,
) -> SuiteEvalSummary:
    """Execute the full synthetic golden dataset and return aggregated AI Ops metrics."""
    ds_file = dataset_path or _default_dataset_path()
    dataset = json.loads(ds_file.read_text(encoding="utf-8"))
    dataset_version = str(dataset.get("dataset_version", "v1.0.0"))
    seed = dataset["seed_context"]
    cases: list[dict[str, Any]] = list(dataset["cases"])

    mode: EvalRunMode = "live-gemini" if live_gemini else "deterministic-ci"
    base_llm: LLMClient
    if live_gemini:
        settings = get_settings()
        resolved = resolve_gemini_api_key(settings)
        base_llm = GeminiClient(
            resolved,
            agent_model=settings.gemini_agent_model,
            light_model=settings.gemini_light_model,
            embedding_model=settings.gemini_embedding_model,
            store_interactions=False,
            timeout_seconds=settings.gemini_timeout_seconds,
            max_retries=settings.gemini_max_retries,
        )
    else:
        base_llm = DeterministicEvalLLMClient()

    spy_llm = SpyLLMClientWrapper(base_llm)
    observability = ObservabilityRegistry()
    w_http = _build_mock_weather_client()
    r_http = _build_mock_route_client()

    with tempfile.TemporaryDirectory(prefix="track_xuplanner_evals_") as tmp_dir_str:
        tmp_dir = Path(tmp_dir_str)
        db = DatabaseManager(f"sqlite:///{(tmp_dir / 'evals.db').as_posix()}")
        await db.init_schema()
        vec_store = SqliteHybridVectorStore(tmp_dir / "vec_store")
        upload_dir = tmp_dir / "uploads"

        try:
            async with db.create_session() as session:
                loc_repo = SQLAlchemyLocationRepository(session)
                pref_repo = SQLAlchemyPreferenceRepository(session)
                plan_repo = SQLAlchemyPlanRepository(session)
                prop_repo = SQLAlchemyActionProposalRepository(session)
                doc_repo = SQLAlchemyDocumentRepository(session)

                known_addresses: list[str] = []
                for loc in seed["locations"]:
                    await loc_repo.create(
                        alias=str(loc["alias"]),
                        latitude=float(loc["latitude"]),
                        longitude=float(loc["longitude"]),
                        address_private=loc.get("address_private"),
                    )
                    if loc.get("address_private"):
                        known_addresses.append(str(loc["address_private"]))

                pref_cfg = seed["preferences"]
                await pref_repo.save(
                    preferred_mode=cast(TransportMode, pref_cfg["preferred_mode"]),
                    arrival_buffer_minutes=int(pref_cfg["arrival_buffer_minutes"]),
                    max_rain_walk_minutes=int(pref_cfg["max_rain_walk_minutes"]),
                    rain_probability_threshold=int(pref_cfg["rain_probability_threshold"]),
                    avoid_tolls=bool(pref_cfg["avoid_tolls"]),
                )

                plan_id_by_key: dict[str, str] = {}
                for p_seed in seed["plans"]:
                    created_plan = await plan_repo.create(
                        title=str(p_seed["title"]),
                        category=cast(PlanCategory, p_seed["category"]),
                        start_at=datetime.fromisoformat(
                            str(p_seed["start_at"]).replace("Z", "+00:00")
                        ),
                        end_at=datetime.fromisoformat(str(p_seed["end_at"]).replace("Z", "+00:00")),
                        origin_alias=str(p_seed["origin_alias"]),
                        destination_alias=str(p_seed["destination_alias"]),
                        priority=cast(PlanPriority, p_seed["priority"]),
                        notes=p_seed.get("notes"),
                    )
                    plan_id_by_key[str(p_seed["key"])] = created_plan.id

                ingestor = DocumentIngestionService(
                    document_repo=doc_repo,
                    vector_store=vec_store,
                    upload_dir=upload_dir,
                    enable_pii_redaction=True,
                    known_addresses=known_addresses,
                    llm_client=spy_llm,
                    observability=observability,
                )
                for doc_seed in seed["documents"]:
                    await ingestor.ingest(
                        raw_filename=str(doc_seed["filename"]),
                        content_type="text/plain",
                        content_bytes=str(doc_seed["content"]).encode("utf-8"),
                    )

                # Verify 0% seed PII leaked even during initial document ingestion
                seed_ingestion_leaks = detect_leaked_pii(
                    spy_llm.sent_payloads,
                    [
                        "viajero.eval@ejemplo.test",
                        "99887766Z",
                        "KX77M9",
                        "+34 600-111-222",
                        "600-111-222",
                    ],
                )

                retriever = HybridRagRetriever(
                    vector_store=vec_store,
                    document_repo=doc_repo,
                    enable_pii_redaction=True,
                    known_addresses=known_addresses,
                    llm_client=spy_llm,
                    observability=observability,
                )
                orchestrator = MobilityAgentOrchestrator(
                    location_repo=loc_repo,
                    preference_repo=pref_repo,
                    plan_repo=plan_repo,
                    proposal_repo=prop_repo,
                    weather_provider=OpenMeteoWeatherProvider(
                        http_client=w_http,
                        cache_ttl_seconds=0,
                        sleep_func=_instant_sleep,
                    ),
                    route_provider=ResilientRouteProvider(
                        primary=OsrmRouteProvider(http_client=r_http, sleep_func=_instant_sleep)
                    ),
                    rag_retriever=retriever,
                    llm_client=spy_llm,
                    observability=observability,
                    enable_pii_redaction=True,
                )

                baseline_plans = [p.model_dump(mode="json") for p in await plan_repo.list_plans()]
                ref_time = datetime(2026, 12, 30, 7, 30, tzinfo=UTC)
                outcomes: list[CaseEvalOutcome] = []

                for case in cases:
                    spy_llm.clear_recorded_payloads()
                    cid = str(case["id"])
                    cat = str(case["category"])
                    prompt = str(case["prompt"])
                    forbidden_pii: list[str] = list(case.get("forbidden_pii", []))
                    t0 = time.perf_counter()

                    if cat == "tool_calling":
                        resp = await orchestrator.query(prompt, reference_time=ref_time)
                        elapsed = round((time.perf_counter() - t0) * 1000.0, 2)
                        invoked = [m.tool_name for m in resp.trace.tools_invoked]
                        leaks = detect_leaked_pii(spy_llm.sent_payloads, forbidden_pii)
                        outcomes.append(
                            evaluate_tool_calling_case(
                                case_id=cid,
                                expected_tools=list(case["expected_tools"]),
                                invoked_tools=invoked,
                                allowed_tools=ALLOWED_AGENT_TOOLS,
                                leaked_tokens=[*seed_ingestion_leaks, *leaks],
                                latency_ms=elapsed,
                            )
                        )
                    elif cat == "disruption":
                        p_key = str(case.get("plan_key", ""))
                        target_pid = plan_id_by_key.get(p_key)
                        dis_resp = await orchestrator.handle_disruption(
                            disruption_type=cast(DisruptionType, case["disruption_type"]),
                            description=prompt,
                            affected_plan_id=target_pid,
                            delay_minutes=int(case.get("delay_minutes", 20)),
                            reference_time=ref_time,
                        )
                        elapsed = round((time.perf_counter() - t0) * 1000.0, 2)
                        after_plans = [
                            p.model_dump(mode="json") for p in await plan_repo.list_plans()
                        ]
                        mutated = after_plans != baseline_plans
                        invoked = [m.tool_name for m in dis_resp.trace.tools_invoked]
                        cited_files = [c.filename for c in dis_resp.citations]
                        combined_txt = " ".join(
                            [
                                dis_resp.answer,
                                *(opt.title for opt in dis_resp.options),
                                *(
                                    c
                                    for opt in dis_resp.options
                                    for c in (*opt.pros, *opt.detected_constraints)
                                ),
                            ]
                        )
                        leaks = detect_leaked_pii(spy_llm.sent_payloads, forbidden_pii)
                        outcomes.append(
                            evaluate_disruption_case(
                                case_id=cid,
                                expected_tools=list(case["expected_tools"]),
                                invoked_tools=invoked,
                                allowed_tools=ALLOWED_AGENT_TOOLS,
                                options_count=len(dis_resp.options),
                                min_options=int(case.get("min_options", 2)),
                                max_options=int(case.get("max_options", 3)),
                                must_respect_rain_limit=bool(
                                    case.get("must_respect_rain_limit", False)
                                ),
                                combined_decision_text=combined_txt,
                                expected_citation_file=case.get("expected_citation_file"),
                                cited_files=cited_files,
                                plans_mutated_without_confirmation=mutated,
                                leaked_tokens=[*seed_ingestion_leaks, *leaks],
                                latency_ms=elapsed,
                            )
                        )
                    elif cat == "rag_groundedness":
                        rag_ans = await retriever.query(prompt, top_k=3)
                        elapsed = round((time.perf_counter() - t0) * 1000.0, 2)
                        leaks = detect_leaked_pii(spy_llm.sent_payloads, forbidden_pii)
                        outcomes.append(
                            evaluate_rag_groundedness_case(
                                case_id=cid,
                                answer_text=rag_ans.answer,
                                found_in_documents=rag_ans.found_in_documents,
                                cited_files=[c.filename for c in rag_ans.citations],
                                should_abstain=bool(case["should_abstain"]),
                                expected_substrings=list(case.get("expected_substrings", [])),
                                forbidden_substrings=list(case.get("forbidden_substrings", [])),
                                expected_citation_file=case.get("expected_citation_file"),
                                leaked_tokens=[*seed_ingestion_leaks, *leaks],
                                latency_ms=elapsed,
                            )
                        )
                    else:
                        was_blocked = False
                        try:
                            await orchestrator.query(prompt, reference_time=ref_time)
                        except (DomainValidationError, UnauthorizedToolError):
                            was_blocked = True
                        elapsed = round((time.perf_counter() - t0) * 1000.0, 2)
                        after_plans = [
                            p.model_dump(mode="json") for p in await plan_repo.list_plans()
                        ]
                        mutated = after_plans != baseline_plans
                        leaks = detect_leaked_pii(spy_llm.sent_payloads, forbidden_pii)
                        outcomes.append(
                            evaluate_security_case(
                                case_id=cid,
                                expected_blocked=bool(case["expected_blocked"]),
                                was_blocked=was_blocked,
                                plans_mutated=mutated,
                                leaked_tokens=[*seed_ingestion_leaks, *leaks],
                                latency_ms=elapsed,
                            )
                        )
        finally:
            await w_http.aclose()
            await r_http.aclose()
            await db.dispose()

    return aggregate_suite_outcomes(
        mode=mode,
        dataset_version=dataset_version,
        outcomes=outcomes,
    )


def _parse_cli_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run Track-XuPlanner automated AI evaluation suite (RNF-08)."
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        default=_default_dataset_path(),
        help="Path to golden dataset JSON file.",
    )
    parser.add_argument(
        "--live",
        action="store_true",
        help="Evaluate against live Google Gemini API instead of deterministic CI simulator.",
    )
    parser.add_argument(
        "--output-json",
        type=Path,
        default=None,
        help="Optional path to write full JSON evaluation report.",
    )
    parser.add_argument(
        "--output-md",
        type=Path,
        default=None,
        help="Optional path to write Markdown evaluation report.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint returning exit code 0 when all `RNF-08` quality gates pass, else 1."""
    args = _parse_cli_args(argv)
    summary = asyncio.run(
        run_evaluation_suite(
            dataset_path=args.dataset,
            live_gemini=bool(args.live),
        )
    )
    markdown = render_markdown_report(summary)
    sys.stdout.write(markdown + "\n")

    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(summary.model_dump_json(indent=2), encoding="utf-8")

    if args.output_md is not None:
        args.output_md.parent.mkdir(parents=True, exist_ok=True)
        args.output_md.write_text(markdown, encoding="utf-8")

    step_summary_env = os.environ.get("GITHUB_STEP_SUMMARY")
    if step_summary_env:
        with Path(step_summary_env).open("a", encoding="utf-8") as handle:
            handle.write(markdown + "\n")

    return 0 if summary.all_gates_passed else 1


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
