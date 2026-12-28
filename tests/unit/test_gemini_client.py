"""Unit tests for `GeminiClient` (`ai/gemini_client.py`) with mocked `google-genai` surfaces."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from typing import Any

import httpx
import pytest
from pydantic import SecretStr

from track_xuplanner.ai.gemini_client import GeminiClient
from track_xuplanner.core.security import ResolvedApiKey
from track_xuplanner.domain.ports import (
    LLMAuthenticationError,
    LLMClient,
    LLMProviderError,
    LLMRateLimitError,
    LLMTimeoutError,
    LLMToolResult,
    ToolDefinition,
    build_stateless_continuation_input,
    build_user_input_step,
)

FAKE_KEY = "UnitGeminiKey_ValidForMockTests12345"  # pragma: allowlist secret


@dataclass
class _FakeUsage:
    total_input_tokens: int = 12
    total_output_tokens: int = 18
    total_thought_tokens: int = 4
    total_tokens: int = 34


@dataclass
class _FakeFunctionCallStep:
    id: str
    name: str
    arguments: Any
    type: str = "function_call"


@dataclass
class _FakeInteraction:
    output_text: str = "Sal a las 08:15 con paraguas."
    usage: _FakeUsage | None = None
    steps: list[Any] | None = None


@dataclass
class _FakeEmbeddingItem:
    values: list[float]


@dataclass
class _FakeEmbedResponse:
    embeddings: list[_FakeEmbeddingItem]


class _FakeUpstreamError(Exception):
    def __init__(self, message: str, code: int) -> None:
        super().__init__(message)
        self.code = code


class _FakeInteractionsResource:
    def __init__(self, outcomes: list[Any]) -> None:
        self._outcomes = list(outcomes)
        self.calls: list[dict[str, Any]] = []

    async def create(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        outcome = self._outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        if asyncio.iscoroutine(outcome):
            return await outcome
        return outcome


class _FakeModelsResource:
    def __init__(self, outcomes: list[Any]) -> None:
        self._outcomes = list(outcomes)
        self.calls: list[dict[str, Any]] = []

    async def embed_content(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        outcome = self._outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


class _FakeAioContext:
    def __init__(
        self,
        interactions: _FakeInteractionsResource,
        models: _FakeModelsResource,
    ) -> None:
        self.interactions = interactions
        self.models = models

    async def __aenter__(self) -> _FakeAioContext:
        return self

    async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        return None


class _FakeSdkClient:
    def __init__(
        self,
        interactions: _FakeInteractionsResource,
        models: _FakeModelsResource,
    ) -> None:
        self.aio = _FakeAioContext(interactions, models)


def _resolved_key() -> ResolvedApiKey:
    return ResolvedApiKey(secret=SecretStr(FAKE_KEY), source="env")


async def _instant_sleep(_seconds: float) -> None:
    return None


async def test_gemini_client_satisfies_protocol_and_enforces_store_false() -> None:
    interactions = _FakeInteractionsResource([_FakeInteraction(usage=_FakeUsage())])
    models = _FakeModelsResource([])
    captured_keys: list[tuple[str, float]] = []

    def factory(raw_key: str, timeout: float) -> Any:
        captured_keys.append((raw_key, timeout))
        return _FakeSdkClient(interactions, models)

    client = GeminiClient(
        _resolved_key(),
        sdk_client_factory=factory,
        sleep_func=_instant_sleep,
    )

    assert isinstance(client, LLMClient)
    result = await client.generate_text(
        "¿A qué hora salgo hoy?",
        tier="agent",
        system_instruction="Eres un copiloto de movilidad.",
        max_output_tokens=256,
    )

    assert captured_keys == [(FAKE_KEY, 30.0)]
    assert len(interactions.calls) == 1
    sent = interactions.calls[0]
    assert sent["model"] == "gemini-4-hydrogen"
    assert sent["store"] is False
    assert sent["system_instruction"] == "Eres un copiloto de movilidad."
    assert sent["generation_config"] == {"max_output_tokens": 256}
    assert "temperature" not in sent.get("generation_config", {})

    assert result.text == "Sal a las 08:15 con paraguas."
    assert result.model == "gemini-4-hydrogen"
    assert result.stored is False
    assert result.usage.total_tokens == 34
    assert result.usage.input_tokens == 12
    assert result.usage.output_tokens == 18


async def test_gemini_client_selects_light_model_tier() -> None:
    interactions = _FakeInteractionsResource([_FakeInteraction(output_text="OK", usage=None)])
    models = _FakeModelsResource([])

    client = GeminiClient(
        _resolved_key(),
        sdk_client_factory=lambda _k, _t: _FakeSdkClient(interactions, models),
        sleep_func=_instant_sleep,
    )

    result = await client.generate_text("Extrae fecha", tier="light")
    assert interactions.calls[0]["model"] == "gemini-3.5-flash-lite"
    assert result.usage.total_tokens == 0


async def test_gemini_client_retries_on_429_and_503_then_succeeds() -> None:
    sleeps: list[float] = []

    async def record_sleep(delay: float) -> None:
        sleeps.append(delay)

    interactions = _FakeInteractionsResource(
        [
            _FakeUpstreamError("Quota burst", 429),
            _FakeUpstreamError("Backend busy", 503),
            _FakeInteraction(output_text="Recuperado tras reintentos"),
        ]
    )
    models = _FakeModelsResource([])

    client = GeminiClient(
        _resolved_key(),
        max_retries=3,
        base_backoff_seconds=0.2,
        sdk_client_factory=lambda _k, _t: _FakeSdkClient(interactions, models),
        sleep_func=record_sleep,
    )

    result = await client.generate_text("Consulta con fallos transitorios")
    assert result.text == "Recuperado tras reintentos"
    assert len(interactions.calls) == 3
    assert len(sleeps) == 2
    assert sleeps[1] >= sleeps[0] * 1.5


async def test_gemini_client_does_not_retry_on_401_authentication_error() -> None:
    interactions = _FakeInteractionsResource([_FakeUpstreamError(f"Invalid key={FAKE_KEY}", 401)])
    models = _FakeModelsResource([])

    client = GeminiClient(
        _resolved_key(),
        max_retries=3,
        sdk_client_factory=lambda _k, _t: _FakeSdkClient(interactions, models),
        sleep_func=_instant_sleep,
    )

    with pytest.raises(LLMAuthenticationError) as exc_info:
        await client.generate_text("Prueba clave inválida")

    assert len(interactions.calls) == 1
    assert FAKE_KEY not in str(exc_info.value)


async def test_gemini_client_exhausts_retries_on_rate_limit_and_timeout() -> None:
    interactions = _FakeInteractionsResource(
        [
            _FakeUpstreamError("Rate limited", 429),
            _FakeUpstreamError("Still rate limited", 429),
        ]
    )
    models = _FakeModelsResource([])

    client = GeminiClient(
        _resolved_key(),
        max_retries=1,
        sdk_client_factory=lambda _k, _t: _FakeSdkClient(interactions, models),
        sleep_func=_instant_sleep,
    )

    with pytest.raises(LLMRateLimitError):
        await client.generate_text("Exceso de llamadas")

    async def _slow_coro() -> Any:
        await asyncio.sleep(0.2)
        return _FakeInteraction()

    timeout_interactions = _FakeInteractionsResource([_slow_coro()])
    timeout_client = GeminiClient(
        _resolved_key(),
        timeout_seconds=0.02,
        max_retries=0,
        sdk_client_factory=lambda _k, _t: _FakeSdkClient(timeout_interactions, models),
        sleep_func=_instant_sleep,
    )

    with pytest.raises(LLMTimeoutError):
        await timeout_client.generate_text("Llamada lenta")


async def test_gemini_client_handles_transport_and_bad_request_errors() -> None:
    interactions = _FakeInteractionsResource([httpx.ConnectError("DNS failure")])
    models = _FakeModelsResource([_FakeUpstreamError("Invalid schema", 400)])

    client = GeminiClient(
        _resolved_key(),
        max_retries=0,
        sdk_client_factory=lambda _k, _t: _FakeSdkClient(interactions, models),
        sleep_func=_instant_sleep,
    )

    with pytest.raises(LLMProviderError) as net_err:
        await client.generate_text("Sin red")
    assert net_err.value.retryable is True

    with pytest.raises(LLMProviderError) as bad_req:
        await client.embed_texts(["Texto válido"])
    assert bad_req.value.retryable is False
    assert bad_req.value.status_code == 400


async def test_gemini_client_embed_texts_and_input_validation() -> None:
    interactions = _FakeInteractionsResource([])
    models = _FakeModelsResource(
        [
            _FakeEmbedResponse(
                embeddings=[
                    _FakeEmbeddingItem(values=[0.1, 0.2, 0.3]),
                    _FakeEmbeddingItem(values=[0.4, 0.5, 0.6]),
                ]
            )
        ]
    )

    client = GeminiClient(
        _resolved_key(),
        sdk_client_factory=lambda _k, _t: _FakeSdkClient(interactions, models),
        sleep_func=_instant_sleep,
    )

    emb = await client.embed_texts(["Reserva hotel", "Entrada museo"], output_dimensionality=3)
    assert emb.model == "gemini-embedding-001"
    assert emb.embeddings == [[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]]
    assert models.calls[0]["model"] == "gemini-embedding-001"

    with pytest.raises(ValueError):
        await client.generate_text("   ")
    with pytest.raises(ValueError):
        await client.generate_text([])
    with pytest.raises(ValueError):
        await client.generate_text("Hola", max_output_tokens=0)
    with pytest.raises(ValueError):
        await client.embed_texts(["", "   "])
    with pytest.raises(ValueError):
        await client.embed_texts(["Texto"], output_dimensionality=0)
    with pytest.raises(ValueError):
        GeminiClient(_resolved_key(), timeout_seconds=0)
    with pytest.raises(ValueError):
        GeminiClient(_resolved_key(), max_retries=-1)


async def test_gemini_client_stateless_tool_calling_and_structured_output() -> None:
    weather_tool = ToolDefinition(
        name="get_weather_forecast",
        description="Query hourly weather forecast by location alias.",
        parameters_json_schema={
            "type": "object",
            "properties": {"location_alias": {"type": "string"}},
            "required": ["location_alias"],
        },
    )
    output_schema = {
        "type": "object",
        "properties": {"answer": {"type": "string"}},
        "required": ["answer"],
    }

    turn1_interaction = _FakeInteraction(
        output_text="",
        usage=_FakeUsage(total_tokens=42),
        steps=[
            _FakeFunctionCallStep(
                id="call_weather_1",
                name="get_weather_forecast",
                arguments='{"location_alias": "Oficina"}',
            )
        ],
    )
    turn2_interaction = _FakeInteraction(
        output_text='{"answer": "Lloverá a las 09:00 cerca de Oficina; sal 15 min antes."}',
        usage=_FakeUsage(total_tokens=65),
        steps=[
            {
                "type": "model_output",
                "content": [
                    {
                        "type": "text",
                        "text": (
                            '{"answer": "Lloverá a las 09:00 cerca de Oficina; sal 15 min antes."}'
                        ),
                    }
                ],
            }
        ],
    )

    interactions = _FakeInteractionsResource([turn1_interaction, turn2_interaction])
    models = _FakeModelsResource([])
    client = GeminiClient(
        _resolved_key(),
        sdk_client_factory=lambda _k, _t: _FakeSdkClient(interactions, models),
        sleep_func=_instant_sleep,
    )

    initial_steps = [build_user_input_step("¿Lloverá al llegar a Oficina?")]
    turn1 = await client.run_interaction_turn(
        initial_steps,
        tools=[weather_tool],
        tool_choice="auto",
        max_output_tokens=400,
    )

    assert turn1.has_tool_calls is True
    assert turn1.stored is False
    assert len(turn1.tool_calls) == 1
    assert turn1.tool_calls[0].call_id == "call_weather_1"
    assert turn1.tool_calls[0].name == "get_weather_forecast"
    assert turn1.tool_calls[0].arguments == {"location_alias": "Oficina"}

    first_req = interactions.calls[0]
    assert first_req["store"] is False
    assert "previous_interaction_id" not in first_req
    assert first_req["tools"] == [weather_tool.to_interaction_tool_param()]
    assert first_req["generation_config"] == {"max_output_tokens": 400, "tool_choice": "auto"}

    # Build stateless continuation turn without server-side session storage
    next_input = build_stateless_continuation_input(
        initial_steps,
        turn1,
        [
            LLMToolResult(
                call_id="call_weather_1",
                name="get_weather_forecast",
                result_json='{"is_rain_risk": true, "precipitation_probability": 80}',
            )
        ],
    )
    assert len(next_input) == 3
    assert next_input[0]["type"] == "user_input"
    assert next_input[1]["type"] == "function_call"
    assert next_input[2]["type"] == "function_result"

    turn2 = await client.run_interaction_turn(
        next_input,
        tools=[weather_tool],
        response_json_schema=output_schema,
    )
    assert turn2.has_tool_calls is False
    assert "Oficina" in turn2.text

    second_req = interactions.calls[1]
    assert second_req["store"] is False
    assert "previous_interaction_id" not in second_req
    assert second_req["response_format"] == {
        "type": "text",
        "mime_type": "application/json",
        "schema": output_schema,
    }


async def test_stateless_helpers_and_malformed_tool_args_validation() -> None:
    with pytest.raises(ValueError):
        build_user_input_step("   ")
    with pytest.raises(ValueError):
        build_stateless_continuation_input(
            [],
            await GeminiClient(
                _resolved_key(),
                sdk_client_factory=lambda _k, _t: _FakeSdkClient(
                    _FakeInteractionsResource([_FakeInteraction(output_text="ok")]),
                    _FakeModelsResource([]),
                ),
                sleep_func=_instant_sleep,
            ).run_interaction_turn("hola"),
            [],
        )

    bad_step_interaction = _FakeInteraction(
        output_text="",
        steps=[_FakeFunctionCallStep(id="c1", name="bad_fn", arguments='["not_a_dict"]')],
    )
    bad_client = GeminiClient(
        _resolved_key(),
        max_retries=0,
        sdk_client_factory=lambda _k, _t: _FakeSdkClient(
            _FakeInteractionsResource([bad_step_interaction]),
            _FakeModelsResource([]),
        ),
        sleep_func=_instant_sleep,
    )
    with pytest.raises(LLMProviderError, match="malformed non-object arguments"):
        await bad_client.run_interaction_turn("ejecuta tool")
