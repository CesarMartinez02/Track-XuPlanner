"""Unit tests for `OpenMeteoWeatherProvider` (`adapters/weather/open_meteo.py`)."""

from __future__ import annotations

from datetime import UTC, datetime

import httpx
import pytest

from track_xuplanner.adapters.weather.open_meteo import OpenMeteoWeatherProvider
from track_xuplanner.domain.models import Coordinates
from track_xuplanner.domain.ports import WeatherProvider, WeatherProviderError


async def _no_sleep(_delay: float) -> None:
    return None


def _sample_open_meteo_payload() -> dict[str, object]:
    return {
        "hourly": {
            "time": [
                "2026-12-27T07:00",
                "2026-12-27T08:00",
                "2026-12-27T09:00",
                "2026-12-27T10:00",
            ],
            "temperature_2m": [13.2, 14.0, 14.8, 15.5],
            "precipitation_probability": [10, 65, 80, 25],
            "precipitation": [0.0, 1.4, 2.1, 0.0],
            "weather_code": [2, 61, 63, 3],
            "wind_speed_10m": [8.0, 14.5, 16.0, 9.2],
        }
    }


async def test_open_meteo_parses_forecast_evaluates_rain_risk_and_caches() -> None:
    call_count = 0

    def handler(_request: httpx.Request) -> httpx.Response:
        nonlocal call_count
        call_count += 1
        return httpx.Response(200, json=_sample_open_meteo_payload())

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http_client:
        provider = OpenMeteoWeatherProvider(
            http_client=http_client,
            cache_ttl_seconds=600,
            sleep_func=_no_sleep,
        )
        assert isinstance(provider, WeatherProvider)

        target = datetime(2026, 12, 27, 8, 10, tzinfo=UTC)
        coords = Coordinates(latitude=4.6097, longitude=-74.0817)

        first = await provider.get_forecast(
            coords,
            target,
            window_hours=2,
            rain_probability_threshold=40,
            location_alias="Casa",
        )
        second = await provider.get_forecast(
            coords,
            target,
            window_hours=2,
            rain_probability_threshold=40,
            location_alias="Hogar",
        )

    assert call_count == 1
    assert first.location_alias == "Casa"
    assert second.location_alias == "Hogar"
    assert first.summary_point.precipitation_probability == 65
    assert first.summary_point.is_rain_risk is True
    assert len(first.hourly) >= 2


async def test_open_meteo_retries_transient_503_then_succeeds() -> None:
    attempts = 0

    def handler(_request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            return httpx.Response(503, text="Service unavailable")
        return httpx.Response(200, json=_sample_open_meteo_payload())

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http_client:
        provider = OpenMeteoWeatherProvider(
            http_client=http_client,
            max_retries=2,
            cache_ttl_seconds=0,
            sleep_func=_no_sleep,
        )
        forecast = await provider.get_forecast(
            Coordinates(latitude=40.4168, longitude=-3.7038),
            datetime(2026, 12, 27, 9, 0, tzinfo=UTC),
        )

    assert attempts == 2
    assert forecast.summary_point.weather_code == 63


async def test_open_meteo_raises_sanitized_error_on_bad_payload_or_network_failure() -> None:
    def bad_payload_handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"unexpected": True})

    async with httpx.AsyncClient(transport=httpx.MockTransport(bad_payload_handler)) as http_client:
        provider = OpenMeteoWeatherProvider(
            http_client=http_client,
            max_retries=0,
            sleep_func=_no_sleep,
        )
        with pytest.raises(WeatherProviderError):
            await provider.get_forecast(
                Coordinates(latitude=40.4, longitude=-3.7),
                datetime(2026, 12, 27, 9, 0, tzinfo=UTC),
            )

    def net_error_handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("Connection refused", request=request)

    async with httpx.AsyncClient(transport=httpx.MockTransport(net_error_handler)) as http_client:
        net_provider = OpenMeteoWeatherProvider(
            http_client=http_client,
            max_retries=1,
            sleep_func=_no_sleep,
        )
        with pytest.raises(WeatherProviderError) as exc_info:
            await net_provider.get_forecast(
                Coordinates(latitude=40.4, longitude=-3.7),
                datetime(2026, 12, 27, 9, 0, tzinfo=UTC),
            )
        assert exc_info.value.retryable is True
