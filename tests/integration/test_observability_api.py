"""Integration tests for `/api/v1/health/metrics` and zero-PII/zero-secret AI Ops telemetry."""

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


async def test_health_metrics_records_sanitized_telemetry_without_pii_or_secrets(
    tmp_path: Path,
) -> None:
    settings = make_settings(
        app_env="test",
        gemini_api_key=None,
        database_url=f"sqlite:///{(tmp_path / 'obs_metrics.db').as_posix()}",
        vector_store_dir=(tmp_path / "obs_vec").as_posix(),
        upload_dir=(tmp_path / "obs_uploads").as_posix(),
        rate_limit_per_minute=50,
    )
    app = create_app(settings=settings)

    w_http = httpx.AsyncClient(
        transport=httpx.MockTransport(
            lambda _req: httpx.Response(
                200,
                json={
                    "hourly": {
                        "time": ["2026-12-30T08:00", "2026-12-30T09:00"],
                        "temperature_2m": [14.0, 15.0],
                        "precipitation_probability": [75, 70],
                        "precipitation": [2.0, 1.5],
                        "weather_code": [61, 61],
                        "wind_speed_10m": [13.0, 12.0],
                    }
                },
            )
        )
    )
    r_http = httpx.AsyncClient(
        transport=httpx.MockTransport(
            lambda _req: httpx.Response(
                200,
                json={"routes": [{"distance": 7500.0, "duration": 1080.0}]},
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

    private_address = "Calle Ultra Privada 742, Apartamento 9B"
    private_email = "auditoria.privada@dominio.test"
    private_phone = "+34 612-345-678"
    private_pnr = "ZX9988"

    try:
        async with AsyncClient(
            transport=ASGITransport(app=app),
            base_url="http://testserver",
        ) as client:
            # Initial snapshot starts clean
            init_resp = await client.get("/api/v1/health/metrics")
            assert init_resp.status_code == 200
            assert init_resp.json()["agent_runs_total"] == 0

            # Seed location with private address + plan
            await client.post(
                "/api/v1/locations",
                json={
                    "alias": "Casa",
                    "latitude": 4.60971,
                    "longitude": -74.08175,
                    "address_private": private_address,
                },
            )
            await client.post(
                "/api/v1/locations",
                json={"alias": "Oficina", "latitude": 4.65333, "longitude": -74.08365},
            )
            plan_resp = await client.post(
                "/api/v1/plans",
                json={
                    "title": "Comité Operativo",
                    "category": "meeting",
                    "start_at": "2026-12-30T09:00:00Z",
                    "end_at": "2026-12-30T10:00:00Z",
                    "origin_alias": "Casa",
                    "destination_alias": "Oficina",
                    "priority": "high",
                },
            )
            assert plan_resp.status_code == 201

            # 1. Ingest reservation document containing PII
            doc_bytes = (
                f"Reserva Comité Operativo. Titular: {private_email}, "
                f"Teléfono: {private_phone}, Localizador: {private_pnr}. "
                "Tolerancia máxima de llegada: 15 minutos."
            ).encode()
            ing_resp = await client.post(
                "/api/v1/documents",
                files={"file": ("reserva_comite.txt", doc_bytes, "text/plain")},
            )
            assert ing_resp.status_code == 201

            # 2. Direct RAG query
            rag_resp = await client.post(
                "/api/v1/documents/query",
                json={"question": "¿Cuál es la tolerancia máxima de llegada?", "top_k": 3},
            )
            assert rag_resp.status_code == 200

            # 3. Assistant query including PII
            ast_resp = await client.post(
                "/api/v1/assistant/query",
                json={
                    "question": (
                        f"Mi correo es {private_email}. ¿A qué hora debo salir hacia Oficina "
                        "si llueve y cuál es la tolerancia en mi reserva?"
                    ),
                    "reference_time": "2026-12-30T07:30:00Z",
                },
            )
            assert ast_resp.status_code == 200

            # 4. Inspect `/api/v1/health/metrics`
            metrics_resp = await client.get("/api/v1/health/metrics")
            assert metrics_resp.status_code == 200
            raw_metrics_text = metrics_resp.text
            metrics = metrics_resp.json()

            assert metrics["documents_ingested_total"] == 1
            assert metrics["rag_queries_total"] >= 1
            assert metrics["agent_runs_total"] == 1
            assert metrics["agent_degraded_runs"] == 1
            assert metrics["agent_avg_latency_ms"] >= 0.0
            assert metrics["agent_p95_latency_ms"] >= 0.0
            assert "deterministic_planner@v1" in metrics["prompt_version_counts"]
            assert "get_agenda_context" in metrics["tools"]
            assert "get_weather_forecast" in metrics["tools"]
            assert "estimate_travel_route" in metrics["tools"]
            assert len(metrics["recent_traces"]) == 1

            # Zero PII leakage in observability endpoint (`RNF-04`, `RNF-09`)
            for sensitive in (private_address, private_email, private_phone, "612-345-678"):
                assert sensitive not in raw_metrics_text
    finally:
        await w_http.aclose()
        await r_http.aclose()
