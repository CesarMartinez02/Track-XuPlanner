"""Async Open-Meteo client with TTL caching, timeouts, and exponential backoff (`RF-07`)."""

from __future__ import annotations

import asyncio
import logging
import secrets
import time
from collections.abc import Awaitable, Callable
from datetime import UTC, datetime, timedelta
from typing import Any

import httpx

from track_xuplanner.core.logging import redact_sensitive_text
from track_xuplanner.domain.models import (
    Coordinates,
    HourlyWeatherPoint,
    WeatherForecast,
    ensure_utc,
)
from track_xuplanner.domain.ports import WeatherProviderError

logger = logging.getLogger(__name__)
_SECURE_RNG = secrets.SystemRandom()
AsyncSleepFunc = Callable[[float], Awaitable[None]]

_RETRYABLE_STATUS_CODES = frozenset({408, 429, 500, 502, 503, 504})
# WMO weather interpretation codes indicating drizzle, rain, snow, showers, or thunderstorms
_WMO_PRECIPITATION_CODES = frozenset(
    {
        51,
        53,
        55,
        56,
        57,
        61,
        63,
        65,
        66,
        67,
        71,
        73,
        75,
        77,
        80,
        81,
        82,
        85,
        86,
        95,
        96,
        99,
    }
)


def _parse_open_meteo_utc(raw_iso: str) -> datetime:
    parsed = datetime.fromisoformat(raw_iso)
    if parsed.tzinfo is None:
        return parsed.replace(tzinfo=UTC)
    return parsed.astimezone(UTC)


class OpenMeteoWeatherProvider:
    """Fetches hourly forecasts from Open-Meteo without requiring an API key."""

    def __init__(
        self,
        *,
        base_url: str = "https://api.open-meteo.com/v1",
        timeout_seconds: float = 10.0,
        max_retries: int = 2,
        base_backoff_seconds: float = 0.4,
        cache_ttl_seconds: int = 600,
        http_client: httpx.AsyncClient | None = None,
        sleep_func: AsyncSleepFunc = asyncio.sleep,
    ) -> None:
        self._base_url = base_url.rstrip("/")
        self._timeout_seconds = timeout_seconds
        self._max_retries = max_retries
        self._base_backoff_seconds = base_backoff_seconds
        self._cache_ttl_seconds = cache_ttl_seconds
        self._http_client = http_client
        self._sleep_func = sleep_func
        self._cache: dict[tuple[Any, ...], tuple[float, WeatherForecast]] = {}

    def _compute_backoff(self, attempt: int) -> float:
        exp = min(6.0, self._base_backoff_seconds * (2**attempt))
        jitter = _SECURE_RNG.uniform(0.0, 0.2 * self._base_backoff_seconds)
        return exp + jitter

    async def _request_forecast_json(self, params: dict[str, Any]) -> dict[str, Any]:
        url = f"{self._base_url}/forecast"
        total_attempts = self._max_retries + 1
        last_err: WeatherProviderError | None = None

        for attempt in range(total_attempts):
            try:
                if self._http_client is not None:
                    response = await self._http_client.get(
                        url,
                        params=params,
                        timeout=self._timeout_seconds,
                    )
                else:
                    async with httpx.AsyncClient(timeout=self._timeout_seconds) as temp_client:
                        response = await temp_client.get(url, params=params)

                if response.status_code == 200:
                    payload = response.json()
                    if not isinstance(payload, dict):
                        raise WeatherProviderError(
                            "Unexpected non-object payload from Open-Meteo.",
                            status_code=502,
                            retryable=False,
                        )
                    return payload

                retryable = response.status_code in _RETRYABLE_STATUS_CODES
                last_err = WeatherProviderError(
                    f"Open-Meteo returned HTTP {response.status_code}.",
                    status_code=response.status_code,
                    retryable=retryable,
                )
            except WeatherProviderError as exc:
                last_err = exc
            except (httpx.TimeoutException, TimeoutError) as exc:
                safe = redact_sensitive_text(str(exc))
                last_err = WeatherProviderError(
                    f"Open-Meteo request timed out: {safe or 'deadline exceeded'}",
                    status_code=504,
                    retryable=True,
                )
            except httpx.TransportError as exc:
                safe = redact_sensitive_text(str(exc))
                last_err = WeatherProviderError(
                    f"Open-Meteo connection error: {safe or 'transport error'}",
                    status_code=502,
                    retryable=True,
                )

            is_last = attempt >= self._max_retries
            if not last_err.retryable or is_last:
                raise last_err

            await self._sleep_func(self._compute_backoff(attempt))

        raise last_err or WeatherProviderError("Open-Meteo request failed.")  # pragma: no cover

    async def get_forecast(
        self,
        coords: Coordinates,
        target_time: datetime,
        *,
        window_hours: int = 3,
        rain_probability_threshold: int = 40,
        location_alias: str | None = None,
    ) -> WeatherForecast:
        """Retrieve hourly forecast points surrounding `target_time`."""
        target_utc = ensure_utc(target_time)
        safe_window = max(1, min(window_hours, 24))
        cache_key = (
            round(coords.latitude, 3),
            round(coords.longitude, 3),
            target_utc.strftime("%Y-%m-%dT%H"),
            safe_window,
            rain_probability_threshold,
        )

        now_mono = time.monotonic()
        if self._cache_ttl_seconds > 0 and cache_key in self._cache:
            expires_at, cached_forecast = self._cache[cache_key]
            if now_mono < expires_at:
                return cached_forecast.model_copy(update={"location_alias": location_alias})
            self._cache.pop(cache_key, None)

        start_date = (target_utc - timedelta(days=1)).strftime("%Y-%m-%d")
        end_date = (target_utc + timedelta(days=1)).strftime("%Y-%m-%d")
        params: dict[str, Any] = {
            "latitude": round(coords.latitude, 4),
            "longitude": round(coords.longitude, 4),
            "hourly": (
                "temperature_2m,precipitation_probability,precipitation,weather_code,wind_speed_10m"
            ),
            "timezone": "UTC",
            "start_date": start_date,
            "end_date": end_date,
        }

        payload = await self._request_forecast_json(params)
        hourly_block = payload.get("hourly")
        if not isinstance(hourly_block, dict) or not hourly_block.get("time"):
            raise WeatherProviderError(
                "Open-Meteo payload did not contain hourly forecast series.",
                status_code=502,
                retryable=False,
            )

        times: list[str] = list(hourly_block.get("time", []))
        temps: list[float] = list(hourly_block.get("temperature_2m", []))
        probs: list[int] = list(hourly_block.get("precipitation_probability", []))
        precips: list[float] = list(hourly_block.get("precipitation", []))
        codes: list[int] = list(hourly_block.get("weather_code", []))
        winds: list[float] = list(hourly_block.get("wind_speed_10m", []))

        all_points: list[HourlyWeatherPoint] = []
        for idx, raw_ts in enumerate(times):
            ts = _parse_open_meteo_utc(raw_ts)
            temp_val = float(temps[idx]) if idx < len(temps) and temps[idx] is not None else 0.0
            prob_val = int(probs[idx]) if idx < len(probs) and probs[idx] is not None else 0
            precip_val = (
                float(precips[idx]) if idx < len(precips) and precips[idx] is not None else 0.0
            )
            code_val = int(codes[idx]) if idx < len(codes) and codes[idx] is not None else 0
            wind_val = float(winds[idx]) if idx < len(winds) and winds[idx] is not None else 0.0
            rain_risk = (
                prob_val >= rain_probability_threshold
                or precip_val >= 0.5
                or code_val in _WMO_PRECIPITATION_CODES
            )
            all_points.append(
                HourlyWeatherPoint(
                    timestamp=ts,
                    temperature_c=round(temp_val, 1),
                    precipitation_probability=max(0, min(100, prob_val)),
                    precipitation_mm=max(0.0, round(precip_val, 2)),
                    weather_code=code_val,
                    wind_speed_kmh=max(0.0, round(wind_val, 1)),
                    is_rain_risk=rain_risk,
                )
            )

        if not all_points:
            raise WeatherProviderError(
                "Open-Meteo returned zero hourly data points.",
                status_code=502,
                retryable=False,
            )

        window_start = target_utc - timedelta(hours=1)
        window_end = target_utc + timedelta(hours=safe_window)
        window_points = [pt for pt in all_points if window_start <= pt.timestamp <= window_end]
        if not window_points:
            window_points = sorted(
                all_points,
                key=lambda pt: abs((pt.timestamp - target_utc).total_seconds()),
            )[: safe_window + 1]
            window_points.sort(key=lambda pt: pt.timestamp)

        closest_point = min(
            all_points,
            key=lambda pt: abs((pt.timestamp - target_utc).total_seconds()),
        )

        forecast = WeatherForecast(
            location_alias=location_alias,
            target_time=target_utc,
            summary_point=closest_point,
            hourly=window_points,
            provider="open-meteo",
        )

        if self._cache_ttl_seconds > 0:
            if len(self._cache) >= 256:
                oldest_key = next(iter(self._cache))
                self._cache.pop(oldest_key, None)
            self._cache[cache_key] = (now_mono + self._cache_ttl_seconds, forecast)

        logger.info(
            "Open-Meteo forecast resolved (alias=%s, rain_risk=%s, points=%d)",
            location_alias or "direct",
            closest_point.is_rain_risk,
            len(window_points),
        )
        return forecast
