"""End-to-end integration tests for Phase 2 locations, preferences, plans, and mobility APIs."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

import httpx
from httpx import ASGITransport, AsyncClient

from tests.conftest import make_settings
from track_xuplanner.adapters.routing.providers import OsrmRouteProvider, ResilientRouteProvider
from track_xuplanner.adapters.weather.open_meteo import OpenMeteoWeatherProvider
from track_xuplanner.api.deps import get_route_provider, get_weather_provider
from track_xuplanner.domain.models import DEGRADED_ROUTE_WARNING
from track_xuplanner.domain.ports import RouteProvider, WeatherProvider
from track_xuplanner.main import create_app


async def _no_sleep(_delay: float) -> None:
    return None


async def test_full_locations_preferences_and_plans_crud_lifecycle(tmp_path: Path) -> None:
    db_file = tmp_path / "phase2_integration.db"
    settings = make_settings(
        app_env="test",
        database_url=f"sqlite:///{db_file.as_posix()}",
    )
    app = create_app(settings=settings)

    async with AsyncClient(
        transport=ASGITransport(app=app),
        base_url="http://testserver",
    ) as client:
        # 1. Default preferences before customization
        pref_default = await client.get("/api/v1/preferences")
        assert pref_default.status_code == 200
        assert pref_default.json()["preferred_mode"] == "transit"

        # 2. Update personal mobility preferences
        pref_saved = await client.put(
            "/api/v1/preferences",
            json={
                "preferred_mode": "cycling",
                "arrival_buffer_minutes": 15,
                "max_rain_walk_minutes": 5,
                "rain_probability_threshold": 35,
                "avoid_tolls": True,
                "accessibility_notes": "Preferir ciclorruta protegida",
            },
        )
        assert pref_saved.status_code == 200
        assert pref_saved.json()["preferred_mode"] == "cycling"
        assert pref_saved.json()["arrival_buffer_minutes"] == 15

        # 3. Register saved locations by alias
        loc_home = await client.post(
            "/api/v1/locations",
            json={
                "alias": "Casa",
                "latitude": 4.60971,
                "longitude": -74.08175,
                "address_private": "Carrera 7 # 10-20",
            },
        )
        assert loc_home.status_code == 201
        assert loc_home.json()["alias"] == "Casa"

        loc_office = await client.post(
            "/api/v1/locations",
            json={
                "alias": "Oficina",
                "latitude": 4.65333,
                "longitude": -74.08365,
            },
        )
        assert loc_office.status_code == 201

        # Case-insensitive duplicate rejection (409)
        dup_resp = await client.post(
            "/api/v1/locations",
            json={"alias": "casa", "latitude": 4.6, "longitude": -74.0},
        )
        assert dup_resp.status_code == 409

        # List and case-insensitive fetch
        all_locs = await client.get("/api/v1/locations")
        assert len(all_locs.json()) == 2
        got_loc = await client.get("/api/v1/locations/oficina")
        assert got_loc.status_code == 200
        assert got_loc.json()["alias"] == "Oficina"

        # 4. Create agenda plan referencing aliases
        created_plan = await client.post(
            "/api/v1/plans",
            json={
                "title": "Standup presencial",
                "category": "meeting",
                "start_at": "2026-12-28T09:00:00Z",
                "end_at": "2026-12-28T10:00:00Z",
                "origin_alias": "Casa",
                "destination_alias": "Oficina",
                "priority": "high",
                "notes": "Llevar portátil",
            },
        )
        assert created_plan.status_code == 201
        plan_id = created_plan.json()["id"]

        # Invalid time range -> 422
        bad_plan = await client.post(
            "/api/v1/plans",
            json={
                "title": "Inválido",
                "start_at": "2026-12-28T11:00:00Z",
                "end_at": "2026-12-28T10:00:00Z",
                "destination_alias": "Oficina",
            },
        )
        assert bad_plan.status_code == 422

        # 5. Renaming "Oficina" -> "Sede Norte" cascades to scheduled plans
        renamed = await client.patch(
            "/api/v1/locations/Oficina",
            json={"alias": "Sede Norte"},
        )
        assert renamed.status_code == 200
        assert renamed.json()["alias"] == "Sede Norte"

        fetched_plan = await client.get(f"/api/v1/plans/{plan_id}")
        assert fetched_plan.status_code == 200
        assert fetched_plan.json()["destination_alias"] == "Sede Norte"

        # Deleting a location referenced by an active scheduled plan returns 409
        blocked_del = await client.delete("/api/v1/locations/Sede Norte")
        assert blocked_del.status_code == 409

        # 6. Filter plans and complete/delete plan
        filtered = await client.get("/api/v1/plans?category=meeting&status=scheduled")
        assert len(filtered.json()) == 1

        patched_plan = await client.patch(
            f"/api/v1/plans/{plan_id}",
            json={"status": "completed", "notes": "Finalizada sin novedad"},
        )
        assert patched_plan.status_code == 200
        assert patched_plan.json()["status"] == "completed"

        # Now deleting "Sede Norte" succeeds because no active `scheduled` plan references it
        ok_loc_del = await client.delete("/api/v1/locations/Sede Norte")
        assert ok_loc_del.status_code == 204

        del_plan = await client.delete(f"/api/v1/plans/{plan_id}")
        assert del_plan.status_code == 204
        assert (await client.get(f"/api/v1/plans/{plan_id}")).status_code == 404

    await app.state.db_manager.dispose()


async def test_mobility_weather_and_degraded_route_endpoints(tmp_path: Path) -> None:
    db_file = tmp_path / "phase2_mobility.db"
    settings = make_settings(
        app_env="test",
        database_url=f"sqlite:///{db_file.as_posix()}",
    )
    app = create_app(settings=settings)

    weather_http = httpx.AsyncClient(
        transport=httpx.MockTransport(
            lambda _req: httpx.Response(
                200,
                json={
                    "hourly": {
                        "time": ["2026-12-28T08:00", "2026-12-28T09:00"],
                        "temperature_2m": [15.0, 16.2],
                        "precipitation_probability": [70, 50],
                        "precipitation": [1.8, 0.6],
                        "weather_code": [61, 61],
                        "wind_speed_10m": [12.0, 10.0],
                    }
                },
            )
        )
    )
    failing_route_http = httpx.AsyncClient(
        transport=httpx.MockTransport(
            lambda req: (_ for _ in ()).throw(httpx.ConnectError("Offline", request=req))
        )
    )

    mock_weather: WeatherProvider = OpenMeteoWeatherProvider(
        http_client=weather_http,
        cache_ttl_seconds=0,
        sleep_func=_no_sleep,
    )
    mock_degraded_route: RouteProvider = ResilientRouteProvider(
        primary=OsrmRouteProvider(
            http_client=failing_route_http,
            max_retries=0,
            sleep_func=_no_sleep,
        ),
        enable_degraded_fallback=True,
    )

    app.dependency_overrides[get_weather_provider] = lambda: mock_weather
    app.dependency_overrides[get_route_provider] = lambda: mock_degraded_route

    try:
        async with AsyncClient(
            transport=ASGITransport(app=app),
            base_url="http://testserver",
        ) as client:
            await client.post(
                "/api/v1/locations",
                json={"alias": "Casa", "latitude": 4.60971, "longitude": -74.08175},
            )
            await client.post(
                "/api/v1/locations",
                json={"alias": "Trabajo", "latitude": 4.65333, "longitude": -74.08365},
            )

            target_iso = datetime(2026, 12, 28, 8, 15, tzinfo=UTC).isoformat()
            w_resp = await client.get(
                "/api/v1/mobility/weather",
                params={"location_alias": "casa", "target_time": target_iso},
            )
            assert w_resp.status_code == 200
            w_json = w_resp.json()
            assert w_json["location_alias"] == "Casa"
            assert w_json["summary_point"]["is_rain_risk"] is True
            assert "4.60971" not in w_resp.text

            r_resp = await client.get(
                "/api/v1/mobility/route",
                params={"origin_alias": "Casa", "destination_alias": "Trabajo"},
            )
            assert r_resp.status_code == 200
            r_json = r_resp.json()
            assert r_json["provider"] == "haversine-fallback"
            assert r_json["degraded"] is True
            assert r_json["warning"] == DEGRADED_ROUTE_WARNING
            assert r_json["distance_km"] > 4.0

            missing_loc = await client.get(
                "/api/v1/mobility/weather",
                params={"location_alias": "Inexistente"},
            )
            assert missing_loc.status_code == 404

            missing_origin = await client.get(
                "/api/v1/mobility/route",
                params={"origin_alias": "Inexistente", "destination_alias": "Trabajo"},
            )
            assert missing_origin.status_code == 404

            missing_dest = await client.get(
                "/api/v1/mobility/route",
                params={"origin_alias": "Casa", "destination_alias": "Inexistente"},
            )
            assert missing_dest.status_code == 404
    finally:
        await weather_http.aclose()
        await failing_route_http.aclose()
        await app.state.db_manager.dispose()


def test_app_lifespan_and_not_found_branches(tmp_path: Path) -> None:
    from fastapi.testclient import TestClient
    from pydantic import SecretStr

    from track_xuplanner.api.deps import build_route_provider

    db_file = tmp_path / "phase2_lifespan.db"
    ors_key = "OrsLifespanKey_1234567890_ValidKey"  # pragma: allowlist secret
    settings = make_settings(
        app_env="test",
        database_url=f"sqlite:///{db_file.as_posix()}",
        openrouteservice_api_key=SecretStr(ors_key),
    )
    route_prov = build_route_provider(settings)
    assert route_prov is not None

    app = create_app(settings=settings)
    with TestClient(app) as sync_client:
        assert sync_client.get("/api/v1/locations/NoExiste").status_code == 404
        assert (
            sync_client.patch("/api/v1/locations/NoExiste", json={"latitude": 1.0}).status_code
            == 404
        )
        assert sync_client.delete("/api/v1/locations/NoExiste").status_code == 404
        assert sync_client.patch("/api/v1/plans/missing-id", json={"notes": "x"}).status_code == 404
        assert sync_client.delete("/api/v1/plans/missing-id").status_code == 404
