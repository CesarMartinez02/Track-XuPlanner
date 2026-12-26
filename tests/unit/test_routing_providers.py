"""Unit tests for OSRM, OpenRouteService, and degraded Haversine routing (`RF-08`, `RNF-05`)."""

from __future__ import annotations

import httpx
import pytest
from pydantic import SecretStr

from track_xuplanner.adapters.routing.providers import (
    OpenRouteServiceProvider,
    OsrmRouteProvider,
    ResilientRouteProvider,
    estimate_haversine_fallback,
)
from track_xuplanner.domain.models import DEGRADED_ROUTE_WARNING, Coordinates
from track_xuplanner.domain.ports import RouteProvider, RouteProviderError

ORIGIN = Coordinates(latitude=4.60971, longitude=-74.08175)
DESTINATION = Coordinates(latitude=4.65333, longitude=-74.08365)
FAKE_ORS_KEY = "OrsUnitSyntheticKey_1234567890_Safe"  # pragma: allowlist secret


async def _no_sleep(_delay: float) -> None:
    return None


async def test_osrm_provider_parses_distance_and_duration() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert "/route/v1/driving/" in str(request.url)
        return httpx.Response(
            200,
            json={"code": "Ok", "routes": [{"distance": 6200.0, "duration": 840.0}]},
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http_client:
        osrm = OsrmRouteProvider(http_client=http_client, sleep_func=_no_sleep)
        assert isinstance(osrm, RouteProvider)
        estimate = await osrm.estimate_route(
            ORIGIN,
            DESTINATION,
            mode="driving",
            origin_alias="Casa",
            destination_alias="Oficina",
        )

    assert estimate.provider == "osrm"
    assert estimate.degraded is False
    assert estimate.warning is None
    assert estimate.distance_km == 6.2
    assert estimate.duration_minutes == 14.0


async def test_openrouteservice_provider_uses_auth_header_and_masks_secret() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.headers.get("Authorization") == FAKE_ORS_KEY
        assert FAKE_ORS_KEY not in str(request.url)
        return httpx.Response(
            200,
            json={
                "features": [{"properties": {"summary": {"distance": 5400.0, "duration": 960.0}}}]
            },
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http_client:
        ors = OpenRouteServiceProvider(
            SecretStr(FAKE_ORS_KEY),
            http_client=http_client,
            sleep_func=_no_sleep,
        )
        assert FAKE_ORS_KEY not in repr(ors)
        estimate = await ors.estimate_route(
            ORIGIN,
            DESTINATION,
            mode="cycling",
            origin_alias="Casa",
            destination_alias="Gimnasio",
        )

    assert estimate.provider == "openrouteservice"
    assert estimate.degraded is False
    assert estimate.warning is None
    assert estimate.distance_km == 5.4
    assert estimate.duration_minutes == 16.0


async def test_resilient_provider_falls_back_from_ors_to_osrm_then_to_degraded_haversine() -> None:
    def failing_handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError(f"Connection down (auth={FAKE_ORS_KEY})", request=request)

    def osrm_ok_handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={"routes": [{"distance": 5800.0, "duration": 900.0}]},
        )

    async with (
        httpx.AsyncClient(transport=httpx.MockTransport(failing_handler)) as broken_client,
        httpx.AsyncClient(transport=httpx.MockTransport(osrm_ok_handler)) as healthy_osrm_client,
    ):
        ors_broken = OpenRouteServiceProvider(
            SecretStr(FAKE_ORS_KEY),
            max_retries=1,
            http_client=broken_client,
            sleep_func=_no_sleep,
        )
        osrm_healthy = OsrmRouteProvider(
            max_retries=0,
            http_client=healthy_osrm_client,
            sleep_func=_no_sleep,
        )

        # Case 1: ORS fails -> secondary OSRM succeeds cleanly
        secondary_recovered = ResilientRouteProvider(primary=ors_broken, secondary=osrm_healthy)
        est_osrm = await secondary_recovered.estimate_route(ORIGIN, DESTINATION, mode="driving")
        assert est_osrm.provider == "osrm"
        assert est_osrm.degraded is False
        assert est_osrm.warning is None

        # Case 2: Both providers fail -> degraded Haversine fallback with connection warning
        osrm_broken = OsrmRouteProvider(
            max_retries=0,
            http_client=broken_client,
            sleep_func=_no_sleep,
        )
        fully_degraded = ResilientRouteProvider(
            primary=ors_broken,
            secondary=osrm_broken,
            enable_degraded_fallback=True,
        )
        est_fallback = await fully_degraded.estimate_route(
            ORIGIN,
            DESTINATION,
            mode="transit",
            origin_alias="Casa",
            destination_alias="Oficina",
        )
        assert est_fallback.provider == "haversine-fallback"
        assert est_fallback.degraded is True
        assert est_fallback.warning == DEGRADED_ROUTE_WARNING
        assert est_fallback.distance_km > 4.0
        assert est_fallback.duration_minutes > 10.0

        # Case 3: Fallback explicitly disabled -> raises sanitized RouteProviderError
        no_fallback = ResilientRouteProvider(
            primary=ors_broken,
            enable_degraded_fallback=False,
        )
        with pytest.raises(RouteProviderError) as exc_info:
            await no_fallback.estimate_route(ORIGIN, DESTINATION)
        assert FAKE_ORS_KEY not in str(exc_info.value)


def test_haversine_zero_distance_returns_zero_with_degraded_notice() -> None:
    same = estimate_haversine_fallback(ORIGIN, ORIGIN, mode="walking")
    assert same.distance_km == 0.0
    assert same.duration_minutes == 0.0
    assert same.degraded is True
    assert same.warning == DEGRADED_ROUTE_WARNING
