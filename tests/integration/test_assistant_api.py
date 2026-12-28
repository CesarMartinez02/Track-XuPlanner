"""Integration tests for `/api/v1/assistant/*`: keyless planner, HITL confirmation, rate limits."""

from __future__ import annotations

from pathlib import Path

import httpx
from httpx import ASGITransport, AsyncClient

from tests.conftest import make_settings
from track_xuplanner.adapters.routing.providers import OsrmRouteProvider, ResilientRouteProvider
from track_xuplanner.adapters.weather.open_meteo import OpenMeteoWeatherProvider
from track_xuplanner.api.deps import get_route_provider, get_weather_provider
from track_xuplanner.main import create_app


async def _no_sleep(_delay: float) -> None:
    return None


async def test_assistant_keyless_query_disruption_options_and_hitl_confirmation(
    tmp_path: Path,
) -> None:
    settings = make_settings(
        app_env="test",
        gemini_api_key=None,
        database_url=f"sqlite:///{(tmp_path / 'assistant.db').as_posix()}",
        vector_store_dir=(tmp_path / "assistant_vec").as_posix(),
        upload_dir=(tmp_path / "assistant_uploads").as_posix(),
        rate_limit_per_minute=30,
    )
    app = create_app(settings=settings)

    w_http = httpx.AsyncClient(
        transport=httpx.MockTransport(
            lambda _req: httpx.Response(
                200,
                json={
                    "hourly": {
                        "time": ["2026-12-29T08:00", "2026-12-29T09:00"],
                        "temperature_2m": [13.5, 14.0],
                        "precipitation_probability": [80, 70],
                        "precipitation": [2.4, 1.5],
                        "weather_code": [63, 61],
                        "wind_speed_10m": [16.0, 14.0],
                    }
                },
            )
        )
    )
    r_http = httpx.AsyncClient(
        transport=httpx.MockTransport(
            lambda _req: httpx.Response(
                200,
                json={"routes": [{"distance": 8200.0, "duration": 1200.0}]},
            )
        )
    )

    app.dependency_overrides[get_weather_provider] = lambda: OpenMeteoWeatherProvider(
        http_client=w_http,
        sleep_func=_no_sleep,
    )
    app.dependency_overrides[get_route_provider] = lambda: ResilientRouteProvider(
        primary=OsrmRouteProvider(http_client=r_http, sleep_func=_no_sleep)
    )

    try:
        async with AsyncClient(
            transport=ASGITransport(app=app),
            base_url="http://testserver",
        ) as client:
            # 1. Seed locations, preferences, scheduled plan, and reservation document
            await client.post(
                "/api/v1/locations",
                json={"alias": "Casa", "latitude": 4.60971, "longitude": -74.08175},
            )
            await client.post(
                "/api/v1/locations",
                json={"alias": "Oficina", "latitude": 4.65333, "longitude": -74.08365},
            )
            plan_resp = await client.post(
                "/api/v1/plans",
                json={
                    "title": "Demo Trimestral",
                    "category": "meeting",
                    "start_at": "2026-12-29T09:00:00Z",
                    "end_at": "2026-12-29T10:00:00Z",
                    "origin_alias": "Casa",
                    "destination_alias": "Oficina",
                    "priority": "high",
                },
            )
            assert plan_resp.status_code == 201
            plan_id = plan_resp.json()["id"]

            await client.post(
                "/api/v1/documents",
                files={
                    "file": (
                        "reserva_sala.txt",
                        b"Demo Trimestral en Oficina: tolerancia de llegada 20 minutos; "
                        b"cancelacion sin costo hasta 3 horas antes.",
                        "text/plain",
                    )
                },
            )

            # 2. Natural-language daily query (`RF-09`)
            q_resp = await client.post(
                "/api/v1/assistant/query",
                json={
                    "question": "¿A qué hora debo salir hacia Oficina si llueve?",
                    "reference_time": "2026-12-29T07:30:00Z",
                },
            )
            assert q_resp.status_code == 200
            q_body = q_resp.json()
            assert q_body["intent"] == "daily_planning"
            assert q_body["degraded"] is True
            assert len(q_body["warnings"]) >= 1
            assert q_body["trace"]["prompt_version"] == "deterministic_planner@v1"

            # 3. Disruption analysis (`RF-10`) -> 3 structured options + pending HITL proposals
            dis_resp = await client.post(
                "/api/v1/assistant/disruptions",
                json={
                    "disruption_type": "rain",
                    "description": "Lluvia torrencial y retraso de 25 minutos al salir",
                    "affected_plan_id": plan_id,
                    "delay_minutes": 25,
                    "reference_time": "2026-12-29T08:00:00Z",
                },
            )
            assert dis_resp.status_code == 200
            dis_body = dis_resp.json()
            assert dis_body["intent"] == "disruption_replan"
            assert 2 <= len(dis_body["options"]) <= 3
            assert len(dis_body["pending_proposals"]) == 3
            assert len(dis_body["citations"]) >= 1

            # Verify plan has NOT changed before explicit HITL confirmation (`RF-11`)
            before_confirm = await client.get(f"/api/v1/plans/{plan_id}")
            assert before_confirm.json()["start_at"] == "2026-12-29T09:00:00Z"
            assert before_confirm.json()["status"] == "scheduled"

            pending_list = await client.get("/api/v1/assistant/proposals?status=pending")
            assert pending_list.status_code == 200
            assert len(pending_list.json()) == 3

            # 4. Reject option 3 (cancel_plan) -> plan remains scheduled
            cancel_prop_id = dis_body["options"][2]["proposal_id"]
            rej_resp = await client.post(
                f"/api/v1/assistant/actions/{cancel_prop_id}/confirm",
                json={"approved": False},
            )
            assert rej_resp.status_code == 200
            assert rej_resp.json()["proposal"]["status"] == "rejected"
            assert rej_resp.json()["updated_plan"] is None

            # 5. Approve option 2 (reschedule_plan +25 min) -> plan start_at updates atomically
            resched_prop_id = dis_body["options"][1]["proposal_id"]
            ok_resp = await client.post(
                f"/api/v1/assistant/actions/{resched_prop_id}/confirm",
                json={"approved": True},
            )
            assert ok_resp.status_code == 200
            assert ok_resp.json()["proposal"]["status"] == "confirmed"
            assert ok_resp.json()["updated_plan"]["start_at"] == "2026-12-29T09:25:00Z"

            # Re-confirming an already resolved proposal returns 409 Conflict
            dup_confirm = await client.post(
                f"/api/v1/assistant/actions/{resched_prop_id}/confirm",
                json={"approved": True},
            )
            assert dup_confirm.status_code == 409
    finally:
        await w_http.aclose()
        await r_http.aclose()
        await app.state.db_manager.dispose()


async def test_assistant_rate_limiter_enforces_429_threshold(tmp_path: Path) -> None:
    settings = make_settings(
        app_env="test",
        gemini_api_key=None,
        database_url=f"sqlite:///{(tmp_path / 'rl.db').as_posix()}",
        vector_store_dir=(tmp_path / "rl_vec").as_posix(),
        upload_dir=(tmp_path / "rl_up").as_posix(),
        rate_limit_per_minute=2,
    )
    app = create_app(settings=settings)

    try:
        async with AsyncClient(
            transport=ASGITransport(app=app),
            base_url="http://testserver",
        ) as client:
            r1 = await client.post("/api/v1/assistant/query", json={"question": "Consulta 1"})
            r2 = await client.post("/api/v1/assistant/query", json={"question": "Consulta 2"})
            r3 = await client.post("/api/v1/assistant/query", json={"question": "Consulta 3"})

            assert r1.status_code == 200
            assert r2.status_code == 200
            assert r3.status_code == 429
    finally:
        await app.state.db_manager.dispose()
