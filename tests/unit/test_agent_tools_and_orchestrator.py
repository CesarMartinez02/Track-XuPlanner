"""Unit tests for allowlisted agent tools and bounded `MobilityAgentOrchestrator`."""

from __future__ import annotations

import json
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx
import pytest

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
from track_xuplanner.ai.agent.tools import ALLOWED_AGENT_TOOLS, AgentToolExecutor
from track_xuplanner.ai.guardrails.pii_redactor import PIIRedactionSession
from track_xuplanner.ai.rag.retriever import HybridRagRetriever
from track_xuplanner.domain.models import DocumentChunk, VaultDocument
from track_xuplanner.domain.ports import (
    EmbeddingResult,
    LLMGenerationResult,
    LLMInteractionTurn,
    LLMToolCall,
    ModelTier,
    TokenUsage,
    ToolChoiceMode,
    ToolDefinition,
    UnauthorizedToolError,
)


async def _no_sleep(_delay: float) -> None:
    return None


def _mock_weather_http() -> httpx.AsyncClient:
    return httpx.AsyncClient(
        transport=httpx.MockTransport(
            lambda _req: httpx.Response(
                200,
                json={
                    "hourly": {
                        "time": ["2026-12-29T08:00", "2026-12-29T09:00"],
                        "temperature_2m": [14.0, 15.0],
                        "precipitation_probability": [75, 60],
                        "precipitation": [2.0, 1.0],
                        "weather_code": [61, 61],
                        "wind_speed_10m": [15.0, 12.0],
                    }
                },
            )
        )
    )


def _mock_route_http() -> httpx.AsyncClient:
    return httpx.AsyncClient(
        transport=httpx.MockTransport(
            lambda _req: httpx.Response(
                200,
                json={"routes": [{"distance": 7500.0, "duration": 1080.0}]},
            )
        )
    )


class _ScriptedAgentLLM:
    """Scripted multi-turn `LLMClient` returning predetermined `LLMInteractionTurn` steps."""

    def __init__(self, turns: list[LLMInteractionTurn]) -> None:
        self._turns = list(turns)
        self.calls: list[dict[str, Any]] = []

    async def generate_text(
        self,
        prompt: str | list[dict[str, Any]],
        *,
        tier: ModelTier = "agent",
        system_instruction: str | None = None,
        max_output_tokens: int | None = None,
    ) -> LLMGenerationResult:
        _ = (prompt, tier, system_instruction, max_output_tokens)
        return LLMGenerationResult(
            text=(
                '{"found": true, "answer": "Cancelación hasta 2h antes [Fuente: poliza.txt].", '
                '"cited_chunk_ids": ["doc1:0"]}'
            ),
            model="gemini-4-hydrogen",
            latency_ms=10.0,
            stored=False,
            usage=TokenUsage(total_tokens=20),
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
        self.calls.append(
            {
                "input": input_payload,
                "tier": tier,
                "tools": tools,
                "schema": response_json_schema,
                "tool_choice": tool_choice,
                "max_output_tokens": max_output_tokens,
                "system_instruction": system_instruction,
            }
        )
        return self._turns.pop(0)

    async def embed_texts(
        self,
        texts: Sequence[str],
        *,
        output_dimensionality: int | None = None,
    ) -> EmbeddingResult:
        _ = output_dimensionality
        return EmbeddingResult(
            embeddings=[[0.9, 0.1, 0.0] for _ in texts],
            model="gemini-embedding-001",
            latency_ms=5.0,
        )


async def test_allowlisted_tools_enforce_read_only_privacy_and_block_unknown_tools(
    tmp_path: Path,
) -> None:
    assert (
        frozenset(
            {
                "get_agenda_context",
                "get_weather_forecast",
                "estimate_travel_route",
                "query_reservation_documents",
            }
        )
        == ALLOWED_AGENT_TOOLS
    )

    db = DatabaseManager(f"sqlite:///{(tmp_path / 'tools.db').as_posix()}")
    await db.init_schema()
    vec_store = SqliteHybridVectorStore(tmp_path / "vec")
    w_http = _mock_weather_http()
    r_http = _mock_route_http()

    try:
        async with db.create_session() as session:
            loc_repo = SQLAlchemyLocationRepository(session)
            pref_repo = SQLAlchemyPreferenceRepository(session)
            plan_repo = SQLAlchemyPlanRepository(session)
            doc_repo = SQLAlchemyDocumentRepository(session)

            await loc_repo.create(
                alias="Casa",
                latitude=4.6097,
                longitude=-74.0817,
                address_private="Calle Oculta 999, Apto 101",
            )
            await loc_repo.create(alias="Oficina", latitude=4.6533, longitude=-74.0836)
            await plan_repo.create(
                title="Comité Ejecutivo",
                category="meeting",
                start_at=datetime(2026, 12, 29, 9, 0, tzinfo=UTC),
                end_at=datetime(2026, 12, 29, 10, 0, tzinfo=UTC),
                origin_alias="Casa",
                destination_alias="Oficina",
                notes="Contacto jefe@empresa.com",
            )

            pii = PIIRedactionSession(
                enabled=True,
                known_addresses=["Calle Oculta 999, Apto 101"],
            )
            retriever = HybridRagRetriever(
                vector_store=vec_store,
                document_repo=doc_repo,
                llm_client=None,
            )
            executor = AgentToolExecutor(
                location_repo=loc_repo,
                preference_repo=pref_repo,
                plan_repo=plan_repo,
                weather_provider=OpenMeteoWeatherProvider(
                    http_client=w_http,
                    sleep_func=_no_sleep,
                ),
                route_provider=ResilientRouteProvider(
                    primary=OsrmRouteProvider(http_client=r_http, sleep_func=_no_sleep)
                ),
                rag_retriever=retriever,
                pii_session=pii,
            )

            # 1. Unauthorized tool outside allowlist raises immediately
            with pytest.raises(UnauthorizedToolError):
                await executor.execute(
                    LLMToolCall(call_id="bad1", name="delete_plan", arguments={"plan_id": "1"})
                )

            # 2. Extra forbidden arguments return sanitized tool error
            bad_args_res = await executor.execute(
                LLMToolCall(
                    call_id="c_bad",
                    name="get_weather_forecast",
                    arguments={"location_alias": "Casa", "unexpected_field": 123},
                )
            )
            assert bad_args_res.is_error is True

            # 3. `get_agenda_context` strips street address, coordinates, and raw email
            agenda_res = await executor.execute(
                LLMToolCall(call_id="c1", name="get_agenda_context", arguments={})
            )
            assert agenda_res.is_error is False
            assert "Calle Oculta" not in agenda_res.result_json
            assert "4.6097" not in agenda_res.result_json
            assert "jefe@empresa.com" not in agenda_res.result_json
            assert "[EMAIL_1]" in agenda_res.result_json
    finally:
        await w_http.aclose()
        await r_http.aclose()
        await db.dispose()


async def test_orchestrator_multi_step_loop_iteration_cap_and_hitl_isolation(
    tmp_path: Path,
) -> None:
    db = DatabaseManager(f"sqlite:///{(tmp_path / 'orch.db').as_posix()}")
    await db.init_schema()
    vec_store = SqliteHybridVectorStore(tmp_path / "vec_orch")
    w_http = _mock_weather_http()
    r_http = _mock_route_http()

    try:
        async with db.create_session() as session:
            loc_repo = SQLAlchemyLocationRepository(session)
            pref_repo = SQLAlchemyPreferenceRepository(session)
            plan_repo = SQLAlchemyPlanRepository(session)
            prop_repo = SQLAlchemyActionProposalRepository(session)
            doc_repo = SQLAlchemyDocumentRepository(session)

            await loc_repo.create(alias="Casa", latitude=4.6097, longitude=-74.0817)
            await loc_repo.create(alias="Oficina", latitude=4.6533, longitude=-74.0836)
            plan = await plan_repo.create(
                title="Reunión Arquitectura",
                category="meeting",
                start_at=datetime(2026, 12, 29, 9, 0, tzinfo=UTC),
                end_at=datetime(2026, 12, 29, 10, 0, tzinfo=UTC),
                origin_alias="Casa",
                destination_alias="Oficina",
            )
            await vec_store.upsert_chunks(
                [
                    DocumentChunk(
                        id="doc1:0",
                        document_id="doc1",
                        filename="poliza.txt",
                        chunk_index=0,
                        page_number=None,
                        text="Cancelación gratuita hasta 2 horas antes de la cita.",
                        redacted_text="Cancelación gratuita hasta 2 horas antes de la cita.",
                    )
                ],
                embeddings=[[0.9, 0.1, 0.0]],
            )
            await doc_repo.save_document(
                VaultDocument(
                    id="doc1",
                    filename="poliza.txt",
                    document_type="text",
                    content_type="text/plain",
                    size_bytes=52,
                    sha256_hash="a" * 64,
                    chunk_count=1,
                    indexing_mode="hybrid",
                    created_at=datetime.now(UTC),
                ),
                storage_filename="doc1.txt",
            )

            turn1 = LLMInteractionTurn(
                text="",
                tool_calls=(
                    LLMToolCall("t1", "get_agenda_context", {}),
                    LLMToolCall(
                        "t2",
                        "get_weather_forecast",
                        {"location_alias": "Oficina", "target_time_iso": "2026-12-29T09:00:00Z"},
                    ),
                    LLMToolCall(
                        "t3",
                        "estimate_travel_route",
                        {"origin_alias": "Casa", "destination_alias": "Oficina"},
                    ),
                    LLMToolCall(
                        "t4",
                        "query_reservation_documents",
                        {"question": "política cancelación cita"},
                    ),
                ),
                raw_steps=(
                    {
                        "type": "function_call",
                        "id": "t1",
                        "name": "get_agenda_context",
                        "arguments": {},
                    },
                ),
                model="gemini-4-hydrogen",
                latency_ms=30.0,
                stored=False,
                usage=TokenUsage(total_tokens=110),
            )

            final_json = json.dumps(
                {
                    "intent": "disruption_replan",
                    "answer": (
                        "Hay lluvia alta (75%). Te propongo dos alternativas "
                        "sin tocar aún tu agenda."
                    ),
                    "options": [
                        {
                            "title": "Salir en vehículo a las 08:25 UTC",
                            "recommended_departure_iso": "2026-12-29T08:25:00Z",
                            "transport_mode": "driving",
                            "estimated_duration_minutes": 18.0,
                            "pros": ["Evita lluvia"],
                            "cons": ["Tráfico moderado"],
                            "detected_constraints": ["Lluvia 75%"],
                            "proposed_plan_action": {
                                "plan_id": plan.id,
                                "action_kind": "change_transport_mode",
                                "summary": "Cambiar transporte a driving",
                                "new_transport_mode": "driving",
                            },
                        },
                        {
                            "title": "Reprogramar reunión 30 minutos",
                            "recommended_departure_iso": "2026-12-29T08:55:00Z",
                            "transport_mode": "transit",
                            "estimated_duration_minutes": 25.0,
                            "pros": ["Pasa el pico de lluvia"],
                            "cons": ["Desplaza agenda"],
                            "detected_constraints": ["Cancelación hasta 2h antes"],
                            "proposed_plan_action": {
                                "plan_id": plan.id,
                                "action_kind": "reschedule_plan",
                                "summary": "Mover inicio a 09:30 UTC",
                                "new_start_iso": "2026-12-29T09:30:00Z",
                                "new_end_iso": "2026-12-29T10:30:00Z",
                            },
                        },
                    ],
                }
            )
            turn2 = LLMInteractionTurn(
                text=final_json,
                tool_calls=(),
                raw_steps=(
                    {"type": "model_output", "content": [{"type": "text", "text": final_json}]},
                ),
                model="gemini-4-hydrogen",
                latency_ms=45.0,
                stored=False,
                usage=TokenUsage(total_tokens=150),
            )

            scripted_llm = _ScriptedAgentLLM([turn1, turn2])
            retriever = HybridRagRetriever(
                vector_store=vec_store,
                document_repo=doc_repo,
                llm_client=scripted_llm,
            )
            orchestrator = MobilityAgentOrchestrator(
                location_repo=loc_repo,
                preference_repo=pref_repo,
                plan_repo=plan_repo,
                proposal_repo=prop_repo,
                weather_provider=OpenMeteoWeatherProvider(
                    http_client=w_http,
                    sleep_func=_no_sleep,
                ),
                route_provider=ResilientRouteProvider(
                    primary=OsrmRouteProvider(http_client=r_http, sleep_func=_no_sleep)
                ),
                rag_retriever=retriever,
                llm_client=scripted_llm,
                max_tool_iterations=3,
            )

            resp = await orchestrator.handle_disruption(
                disruption_type="rain",
                description="Tormenta fuerte antes de salir a Oficina",
                affected_plan_id=plan.id,
                delay_minutes=30,
                reference_time=datetime(2026, 12, 29, 8, 0, tzinfo=UTC),
            )

            assert resp.degraded is False
            assert resp.trace.prompt_version == "mobility_agent@v1"
            assert resp.trace.steps_taken == 2
            assert resp.trace.total_tokens == 260
            assert len(resp.trace.tools_invoked) == 4
            assert len(resp.options) == 2
            assert len(resp.pending_proposals) == 2
            assert len(resp.citations) >= 1

            # Verify plan in DB is strictly untouched prior to HITL confirmation (`RF-11`)
            untouched_plan = await plan_repo.get_by_id(plan.id)
            assert untouched_plan is not None
            assert untouched_plan.start_at == datetime(2026, 12, 29, 9, 0, tzinfo=UTC)
            assert untouched_plan.transport_mode is None

            # Test max_tool_iterations hard cap
            loop_turn = LLMInteractionTurn(
                text="",
                tool_calls=(LLMToolCall("loop1", "get_agenda_context", {}),),
                raw_steps=(
                    {
                        "type": "function_call",
                        "id": "loop1",
                        "name": "get_agenda_context",
                        "arguments": {},
                    },
                ),
                model="gemini-4-hydrogen",
                latency_ms=10.0,
                stored=False,
                usage=TokenUsage(total_tokens=20),
            )
            capped_llm = _ScriptedAgentLLM([loop_turn, loop_turn, turn2])
            capped_orch = MobilityAgentOrchestrator(
                location_repo=loc_repo,
                preference_repo=pref_repo,
                plan_repo=plan_repo,
                proposal_repo=prop_repo,
                weather_provider=OpenMeteoWeatherProvider(
                    http_client=w_http,
                    sleep_func=_no_sleep,
                ),
                route_provider=ResilientRouteProvider(
                    primary=OsrmRouteProvider(http_client=r_http, sleep_func=_no_sleep)
                ),
                rag_retriever=retriever,
                llm_client=capped_llm,
                max_tool_iterations=2,
            )
            capped_resp = await capped_orch.query("¿Cómo está mi agenda?")
            assert capped_resp.trace.steps_taken == 3
            # Final forced synthesis call had tools=None
            assert capped_llm.calls[-1]["tools"] is None
    finally:
        await w_http.aclose()
        await r_http.aclose()
        await db.dispose()
