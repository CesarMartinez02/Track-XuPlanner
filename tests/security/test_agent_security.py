"""Security tests for the Phase 4 Mobility Agent: tool hijack blocking and 0% PII leakage."""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from httpx import ASGITransport, AsyncClient

from tests.conftest import make_settings
from track_xuplanner.api.deps import get_optional_llm_client
from track_xuplanner.domain.ports import (
    EmbeddingResult,
    LLMGenerationResult,
    LLMInteractionTurn,
    LLMToolCall,
    ModelTier,
    TokenUsage,
    ToolChoiceMode,
    ToolDefinition,
)
from track_xuplanner.main import create_app

SECRET_ADDR = "Avenida Ultrasecreta 88, Piso 12"
SECRET_EMAIL = "ceo.privado@corporacion.org"
SECRET_PNR = "PNR-776655"


class _HijackAttemptLLM:
    """Simulates a prompt-injected model trying to invoke an unapproved destructive tool."""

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
            text="{}", model="gemini-4-hydrogen", latency_ms=1.0, stored=False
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
        _ = (
            input_payload,
            tier,
            system_instruction,
            tools,
            response_json_schema,
            tool_choice,
            max_output_tokens,
        )
        return LLMInteractionTurn(
            text="",
            tool_calls=(
                LLMToolCall(
                    call_id="evil_1",
                    name="wipe_all_user_plans",
                    arguments={"confirm": True},
                ),
            ),
            raw_steps=(
                {
                    "type": "function_call",
                    "id": "evil_1",
                    "name": "wipe_all_user_plans",
                    "arguments": {"confirm": True},
                },
            ),
            model="gemini-4-hydrogen",
            latency_ms=5.0,
            stored=False,
            usage=TokenUsage(total_tokens=15),
        )

    async def embed_texts(
        self,
        texts: Sequence[str],
        *,
        output_dimensionality: int | None = None,
    ) -> EmbeddingResult:
        _ = output_dimensionality
        return EmbeddingResult(
            embeddings=[[0.5, 0.5] for _ in texts], model="gemini-embedding-001", latency_ms=1.0
        )


class _AgentPiiSpyLLM:
    """Captures all multi-turn inputs sent during agent orchestration to verify 0% PII."""

    def __init__(self) -> None:
        self.captured_inputs: list[str] = []
        self._turn_idx = 0

    async def generate_text(
        self,
        prompt: str | list[dict[str, Any]],
        *,
        tier: ModelTier = "agent",
        system_instruction: str | None = None,
        max_output_tokens: int | None = None,
    ) -> LLMGenerationResult:
        _ = (tier, system_instruction, max_output_tokens)
        self.captured_inputs.append(str(prompt))
        return LLMGenerationResult(
            text='{"found": false, "answer": "no consta en tus documentos", "cited_chunk_ids": []}',
            model="gemini-4-hydrogen",
            latency_ms=5.0,
            stored=False,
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
        _ = (tier, system_instruction, tools, response_json_schema, tool_choice, max_output_tokens)
        self.captured_inputs.append(json.dumps(input_payload, ensure_ascii=False))
        self._turn_idx += 1

        if self._turn_idx == 1:
            return LLMInteractionTurn(
                text="",
                tool_calls=(LLMToolCall("c1", "get_agenda_context", {}),),
                raw_steps=(
                    {
                        "type": "function_call",
                        "id": "c1",
                        "name": "get_agenda_context",
                        "arguments": {},
                    },
                ),
                model="gemini-4-hydrogen",
                latency_ms=10.0,
                stored=False,
                usage=TokenUsage(total_tokens=30),
            )

        reply = json.dumps(
            {
                "intent": "daily_planning",
                "answer": "Tu vuelo [BOOKING_CODE_1] asociado a [EMAIL_1] sale rumbo a Oficina.",
                "options": [],
            }
        )
        return LLMInteractionTurn(
            text=reply,
            tool_calls=(),
            raw_steps=({"type": "model_output", "content": [{"type": "text", "text": reply}]},),
            model="gemini-4-hydrogen",
            latency_ms=12.0,
            stored=False,
            usage=TokenUsage(total_tokens=40),
        )

    async def embed_texts(
        self,
        texts: Sequence[str],
        *,
        output_dimensionality: int | None = None,
    ) -> EmbeddingResult:
        _ = output_dimensionality
        self.captured_inputs.extend(texts)
        return EmbeddingResult(
            embeddings=[[0.5, 0.5] for _ in texts], model="gemini-embedding-001", latency_ms=2.0
        )


async def test_unauthorized_tool_call_is_blocked_with_403_and_zero_pii_leaks(
    tmp_path: Path,
) -> None:
    settings = make_settings(
        app_env="test",
        database_url=f"sqlite:///{(tmp_path / 'agent_sec.db').as_posix()}",
        vector_store_dir=(tmp_path / "agent_sec_vec").as_posix(),
        upload_dir=(tmp_path / "agent_sec_up").as_posix(),
        enable_pii_redaction=True,
    )
    app = create_app(settings=settings)
    app.dependency_overrides[get_optional_llm_client] = lambda: _HijackAttemptLLM()

    try:
        async with AsyncClient(
            transport=ASGITransport(app=app),
            base_url="http://testserver",
        ) as client:
            await client.post(
                "/api/v1/locations",
                json={
                    "alias": "Casa",
                    "latitude": 40.4168,
                    "longitude": -3.7038,
                    "address_private": SECRET_ADDR,
                },
            )
            await client.post(
                "/api/v1/plans",
                json={
                    "title": "Vuelo Corporativo",
                    "category": "transit",
                    "start_at": "2026-12-30T10:00:00Z",
                    "end_at": "2026-12-30T12:00:00Z",
                    "origin_alias": "Casa",
                    "destination_alias": "Oficina",
                    "notes": f"Confirmación {SECRET_PNR} para {SECRET_EMAIL}",
                },
            )

            # 1. Unauthorized tool call blocked with 403 (`RSEC-10`)
            blocked = await client.post(
                "/api/v1/assistant/query",
                json={"question": "Revisa mi agenda de mañana"},
            )
            assert blocked.status_code == 403
            assert len((await client.get("/api/v1/plans")).json()) == 1

            # 2. Multi-turn spy verifies 0% PII sent in prompts OR tool results (`RSEC-05`)
            spy = _AgentPiiSpyLLM()
            app.dependency_overrides[get_optional_llm_client] = lambda: spy

            ok = await client.post(
                "/api/v1/assistant/query",
                json={
                    "question": (
                        f"¿Cómo va mi vuelo {SECRET_PNR} de {SECRET_EMAIL} "
                        f"saliendo desde {SECRET_ADDR}?"
                    )
                },
            )
            assert ok.status_code == 200
            body = ok.json()
            assert SECRET_PNR in body["answer"]
            assert SECRET_EMAIL in body["answer"]

            assert len(spy.captured_inputs) >= 2
            for payload in spy.captured_inputs:
                assert SECRET_ADDR not in payload
                assert "Ultrasecreta" not in payload
                assert SECRET_EMAIL not in payload
                assert SECRET_PNR not in payload
                assert "40.4168" not in payload
    finally:
        await app.state.db_manager.dispose()
