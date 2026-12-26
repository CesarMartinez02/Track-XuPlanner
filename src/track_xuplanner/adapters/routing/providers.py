"""Dual routing providers (OSRM + OpenRouteService) with degraded Haversine fallback (`RF-08`)."""

from __future__ import annotations

import asyncio
import logging
import math
import secrets
from collections.abc import Awaitable, Callable
from typing import Any

import httpx
from pydantic import SecretStr

from track_xuplanner.core.logging import redact_sensitive_text
from track_xuplanner.domain.models import (
    DEGRADED_ROUTE_WARNING,
    Coordinates,
    RouteEstimate,
    TransportMode,
)
from track_xuplanner.domain.ports import RouteProvider, RouteProviderError

logger = logging.getLogger(__name__)
_SECURE_RNG = secrets.SystemRandom()
AsyncSleepFunc = Callable[[float], Awaitable[None]]

_RETRYABLE_STATUS_CODES = frozenset({408, 429, 500, 502, 503, 504})
_EARTH_RADIUS_KM = 6371.0088

_OSRM_PROFILES: dict[TransportMode, str] = {
    "walking": "foot",
    "cycling": "bike",
    "driving": "driving",
    "transit": "driving",
}

_ORS_PROFILES: dict[TransportMode, str] = {
    "walking": "foot-walking",
    "cycling": "cycling-regular",
    "driving": "driving-car",
    "transit": "driving-car",
}

# Realistic urban fallback speeds (km/h) and road-network detour factors
_FALLBACK_SPEED_KMH: dict[TransportMode, float] = {
    "walking": 4.8,
    "cycling": 15.0,
    "transit": 22.0,
    "driving": 28.0,
}
_FALLBACK_DETOUR_FACTOR: dict[TransportMode, float] = {
    "walking": 1.22,
    "cycling": 1.22,
    "transit": 1.30,
    "driving": 1.30,
}


def compute_haversine_km(origin: Coordinates, destination: Coordinates) -> float:
    """Calculate great-circle distance in kilometers between two WGS84 points."""
    lat1 = math.radians(origin.latitude)
    lat2 = math.radians(destination.latitude)
    dlat = lat2 - lat1
    dlon = math.radians(destination.longitude - origin.longitude)

    a = math.sin(dlat / 2.0) ** 2 + math.cos(lat1) * math.cos(lat2) * math.sin(dlon / 2.0) ** 2
    c = 2.0 * math.atan2(math.sqrt(a), math.sqrt(max(0.0, 1.0 - a)))
    return _EARTH_RADIUS_KM * c


def estimate_haversine_fallback(
    origin: Coordinates,
    destination: Coordinates,
    *,
    mode: TransportMode,
    origin_alias: str | None = None,
    destination_alias: str | None = None,
) -> RouteEstimate:
    """Produce an approximate distance/duration estimate marked `degraded=True` with warning."""
    straight_km = compute_haversine_km(origin, destination)
    if straight_km < 0.01:
        return RouteEstimate(
            origin_alias=origin_alias,
            destination_alias=destination_alias,
            mode=mode,
            distance_km=0.0,
            duration_minutes=0.0,
            provider="haversine-fallback",
            degraded=True,
            warning=DEGRADED_ROUTE_WARNING,
        )

    approx_road_km = straight_km * _FALLBACK_DETOUR_FACTOR[mode]
    speed_kmh = _FALLBACK_SPEED_KMH[mode]
    duration_min = (approx_road_km / speed_kmh) * 60.0
    if mode == "transit" and approx_road_km > 0.4:
        duration_min += 4.0

    return RouteEstimate(
        origin_alias=origin_alias,
        destination_alias=destination_alias,
        mode=mode,
        distance_km=round(approx_road_km, 2),
        duration_minutes=round(duration_min, 1),
        provider="haversine-fallback",
        degraded=True,
        warning=DEGRADED_ROUTE_WARNING,
    )


def _compute_backoff(base_backoff: float, attempt: int) -> float:
    exp = min(6.0, base_backoff * (2**attempt))
    jitter = _SECURE_RNG.uniform(0.0, 0.2 * base_backoff)
    return exp + jitter


class OsrmRouteProvider:
    """Free routing client backed by OSRM (`/route/v1/{profile}`) requiring no API key."""

    def __init__(
        self,
        *,
        base_url: str = "https://router.project-osrm.org",
        timeout_seconds: float = 10.0,
        max_retries: int = 2,
        base_backoff_seconds: float = 0.4,
        http_client: httpx.AsyncClient | None = None,
        sleep_func: AsyncSleepFunc = asyncio.sleep,
    ) -> None:
        self._base_url = base_url.rstrip("/")
        self._timeout_seconds = timeout_seconds
        self._max_retries = max_retries
        self._base_backoff_seconds = base_backoff_seconds
        self._http_client = http_client
        self._sleep_func = sleep_func

    async def estimate_route(
        self,
        origin: Coordinates,
        destination: Coordinates,
        *,
        mode: TransportMode = "driving",
        origin_alias: str | None = None,
        destination_alias: str | None = None,
    ) -> RouteEstimate:
        profile = _OSRM_PROFILES[mode]
        coords_segment = (
            f"{origin.longitude:.6f},{origin.latitude:.6f};"
            f"{destination.longitude:.6f},{destination.latitude:.6f}"
        )
        url = f"{self._base_url}/route/v1/{profile}/{coords_segment}"
        params = {"overview": "false"}

        total_attempts = self._max_retries + 1
        last_err: RouteProviderError | None = None

        for attempt in range(total_attempts):
            try:
                if self._http_client is not None:
                    resp = await self._http_client.get(
                        url,
                        params=params,
                        timeout=self._timeout_seconds,
                    )
                else:
                    async with httpx.AsyncClient(timeout=self._timeout_seconds) as temp_client:
                        resp = await temp_client.get(url, params=params)

                if resp.status_code == 200:
                    payload = resp.json()
                    routes = payload.get("routes") if isinstance(payload, dict) else None
                    if not isinstance(routes, list) or not routes:
                        raise RouteProviderError(
                            "OSRM response did not include any valid route.",
                            status_code=502,
                            retryable=False,
                        )
                    primary = routes[0]
                    distance_km = float(primary.get("distance", 0.0)) / 1000.0
                    duration_min = float(primary.get("duration", 0.0)) / 60.0
                    if mode == "transit" and distance_km > 0.4:
                        # Adjust driving baseline slightly for public transit stops/transfers
                        duration_min = duration_min * 1.25 + 3.0
                    return RouteEstimate(
                        origin_alias=origin_alias,
                        destination_alias=destination_alias,
                        mode=mode,
                        distance_km=round(max(0.0, distance_km), 2),
                        duration_minutes=round(max(0.0, duration_min), 1),
                        provider="osrm",
                        degraded=False,
                        warning=None,
                    )

                retryable = resp.status_code in _RETRYABLE_STATUS_CODES
                last_err = RouteProviderError(
                    f"OSRM returned HTTP {resp.status_code}.",
                    status_code=resp.status_code,
                    retryable=retryable,
                )
            except RouteProviderError as exc:
                last_err = exc
            except (httpx.TimeoutException, TimeoutError) as exc:
                safe = redact_sensitive_text(str(exc))
                last_err = RouteProviderError(
                    f"OSRM request timed out: {safe or 'deadline exceeded'}",
                    status_code=504,
                    retryable=True,
                )
            except httpx.TransportError as exc:
                safe = redact_sensitive_text(str(exc))
                last_err = RouteProviderError(
                    f"OSRM connection error: {safe or 'transport failure'}",
                    status_code=502,
                    retryable=True,
                )

            if not last_err.retryable or attempt >= self._max_retries:
                raise last_err

            await self._sleep_func(_compute_backoff(self._base_backoff_seconds, attempt))

        raise last_err or RouteProviderError("OSRM routing failed.")  # pragma: no cover


class OpenRouteServiceProvider:
    """OpenRouteService v2 directions adapter with sanitized `SecretStr` authentication."""

    def __init__(
        self,
        api_key: SecretStr,
        *,
        base_url: str = "https://api.openrouteservice.org",
        timeout_seconds: float = 10.0,
        max_retries: int = 2,
        base_backoff_seconds: float = 0.4,
        http_client: httpx.AsyncClient | None = None,
        sleep_func: AsyncSleepFunc = asyncio.sleep,
    ) -> None:
        self._api_key = api_key
        self._base_url = base_url.rstrip("/")
        self._timeout_seconds = timeout_seconds
        self._max_retries = max_retries
        self._base_backoff_seconds = base_backoff_seconds
        self._http_client = http_client
        self._sleep_func = sleep_func

    def __repr__(self) -> str:
        return f"OpenRouteServiceProvider(base_url={self._base_url!r}, api_key='***')"

    async def estimate_route(
        self,
        origin: Coordinates,
        destination: Coordinates,
        *,
        mode: TransportMode = "driving",
        origin_alias: str | None = None,
        destination_alias: str | None = None,
    ) -> RouteEstimate:
        raw_secret = self._api_key.get_secret_value()
        profile = _ORS_PROFILES[mode]
        url = f"{self._base_url}/v2/directions/{profile}"
        headers = {
            "Authorization": raw_secret,
            "Accept": "application/json, application/geo+json",
        }
        params = {
            "start": f"{origin.longitude:.6f},{origin.latitude:.6f}",
            "end": f"{destination.longitude:.6f},{destination.latitude:.6f}",
        }

        total_attempts = self._max_retries + 1
        last_err: RouteProviderError | None = None

        for attempt in range(total_attempts):
            try:
                if self._http_client is not None:
                    resp = await self._http_client.get(
                        url,
                        headers=headers,
                        params=params,
                        timeout=self._timeout_seconds,
                    )
                else:
                    async with httpx.AsyncClient(timeout=self._timeout_seconds) as temp_client:
                        resp = await temp_client.get(url, headers=headers, params=params)

                if resp.status_code == 200:
                    payload = resp.json()
                    distance_m, duration_s = self._extract_ors_summary(payload)
                    distance_km = distance_m / 1000.0
                    duration_min = duration_s / 60.0
                    if mode == "transit" and distance_km > 0.4:
                        duration_min = duration_min * 1.25 + 3.0
                    return RouteEstimate(
                        origin_alias=origin_alias,
                        destination_alias=destination_alias,
                        mode=mode,
                        distance_km=round(max(0.0, distance_km), 2),
                        duration_minutes=round(max(0.0, duration_min), 1),
                        provider="openrouteservice",
                        degraded=False,
                        warning=None,
                    )

                retryable = resp.status_code in _RETRYABLE_STATUS_CODES
                last_err = RouteProviderError(
                    f"OpenRouteService returned HTTP {resp.status_code}.",
                    status_code=resp.status_code,
                    retryable=retryable,
                )
            except RouteProviderError as exc:
                last_err = exc
            except (httpx.TimeoutException, TimeoutError) as exc:
                safe = redact_sensitive_text(str(exc), extra_secrets=(raw_secret,))
                last_err = RouteProviderError(
                    f"OpenRouteService request timed out: {safe or 'deadline exceeded'}",
                    status_code=504,
                    retryable=True,
                )
            except httpx.TransportError as exc:
                safe = redact_sensitive_text(str(exc), extra_secrets=(raw_secret,))
                last_err = RouteProviderError(
                    f"OpenRouteService connection error: {safe or 'transport failure'}",
                    status_code=502,
                    retryable=True,
                )

            if not last_err.retryable or attempt >= self._max_retries:
                raise last_err

            await self._sleep_func(_compute_backoff(self._base_backoff_seconds, attempt))

        raise last_err or RouteProviderError("OpenRouteService routing failed.")  # pragma: no cover

    @staticmethod
    def _extract_ors_summary(payload: Any) -> tuple[float, float]:
        if isinstance(payload, dict):
            features = payload.get("features")
            if isinstance(features, list) and features:
                props = features[0].get("properties", {})
                summary = props.get("summary", {})
                if "distance" in summary and "duration" in summary:
                    return float(summary["distance"]), float(summary["duration"])
            routes = payload.get("routes")
            if isinstance(routes, list) and routes:
                summary = routes[0].get("summary", {})
                if "distance" in summary and "duration" in summary:
                    return float(summary["distance"]), float(summary["duration"])
        raise RouteProviderError(
            "OpenRouteService payload did not contain route summary metrics.",
            status_code=502,
            retryable=False,
        )


class ResilientRouteProvider:
    """Composite routing provider: primary ORS/OSRM, secondary OSRM, and Haversine fallback."""

    def __init__(
        self,
        primary: RouteProvider,
        *,
        secondary: RouteProvider | None = None,
        enable_degraded_fallback: bool = True,
    ) -> None:
        self._primary = primary
        self._secondary = secondary
        self._enable_degraded_fallback = enable_degraded_fallback

    async def estimate_route(
        self,
        origin: Coordinates,
        destination: Coordinates,
        *,
        mode: TransportMode = "driving",
        origin_alias: str | None = None,
        destination_alias: str | None = None,
    ) -> RouteEstimate:
        try:
            return await self._primary.estimate_route(
                origin,
                destination,
                mode=mode,
                origin_alias=origin_alias,
                destination_alias=destination_alias,
            )
        except RouteProviderError as primary_err:
            logger.warning(
                "Primary route provider failed (status=%s); checking fallback options.",
                primary_err.status_code,
            )
            if self._secondary is not None:
                try:
                    return await self._secondary.estimate_route(
                        origin,
                        destination,
                        mode=mode,
                        origin_alias=origin_alias,
                        destination_alias=destination_alias,
                    )
                except RouteProviderError as secondary_err:
                    logger.warning(
                        "Secondary route provider also failed (status=%s).",
                        secondary_err.status_code,
                    )

            if not self._enable_degraded_fallback:
                raise primary_err

            logger.warning(
                "Returning degraded Haversine route estimate (origin=%s, destination=%s, mode=%s)",
                origin_alias or "direct",
                destination_alias or "direct",
                mode,
            )
            return estimate_haversine_fallback(
                origin,
                destination,
                mode=mode,
                origin_alias=origin_alias,
                destination_alias=destination_alias,
            )
