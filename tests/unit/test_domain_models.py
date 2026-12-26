"""Unit tests for Phase 2 domain models, invariants, and DB URL normalization."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from pydantic import ValidationError

from track_xuplanner.adapters.db.session import normalize_async_database_url
from track_xuplanner.domain.models import (
    DEGRADED_ROUTE_WARNING,
    MobilityPreference,
    Plan,
    RouteEstimate,
    SavedLocation,
    clean_alias_display,
    normalize_alias_key,
)


def test_saved_location_normalizes_alias_and_hides_private_address_in_llm_view() -> None:
    now = datetime(2026, 12, 26, 12, 0, tzinfo=UTC)
    loc = SavedLocation(
        id="loc-1",
        alias="  Mi   Casa  ",
        latitude=4.60971,
        longitude=-74.08175,
        address_private="Calle Falsa 123, Apto 502",
        created_at=now,
        updated_at=now,
    )

    assert loc.alias == "Mi Casa"
    assert normalize_alias_key(loc.alias) == "mi casa"
    assert loc.coordinates.latitude == 4.60971

    llm_view = loc.to_llm_safe_view()
    assert llm_view == {"id": "loc-1", "alias": "Mi Casa"}
    serialized = str(llm_view)
    assert "Calle Falsa" not in serialized
    assert "4.60971" not in serialized
    assert "-74.08175" not in serialized


def test_empty_alias_raises_validation_error() -> None:
    with pytest.raises(ValueError):
        normalize_alias_key("   ")
    with pytest.raises(ValueError):
        clean_alias_display("  ")


def test_plan_enforces_time_order_and_safe_llm_projection() -> None:
    start = datetime(2026, 12, 27, 9, 0)  # naive -> normalized to UTC
    end = start + timedelta(hours=1)
    plan = Plan(
        id="plan-1",
        title="  Reunión trimestral  ",
        category="meeting",
        start_at=start,
        end_at=end,
        origin_alias="  Casa ",
        destination_alias=" Oficina ",
        priority="high",
        created_at=start,
        updated_at=start,
    )

    assert plan.title == "Reunión trimestral"
    assert plan.origin_alias == "Casa"
    assert plan.destination_alias == "Oficina"
    assert plan.start_at.tzinfo == UTC

    safe_view = plan.to_llm_safe_view()
    assert safe_view["destination_alias"] == "Oficina"
    assert safe_view["priority"] == "high"

    with pytest.raises(ValidationError):
        Plan(
            id="plan-bad",
            title="Horario invertido",
            start_at=end,
            end_at=start,
            destination_alias="Oficina",
            created_at=start,
            updated_at=start,
        )


def test_mobility_preference_defaults_and_route_degraded_warning() -> None:
    pref = MobilityPreference()
    assert pref.preferred_mode == "transit"
    assert pref.arrival_buffer_minutes == 10
    assert pref.max_rain_walk_minutes == 10
    assert pref.rain_probability_threshold == 40

    degraded_route = RouteEstimate(
        origin_alias="Casa",
        destination_alias="Oficina",
        mode="driving",
        distance_km=8.5,
        duration_minutes=18.2,
        provider="haversine-fallback",
        degraded=True,
    )
    assert degraded_route.warning == DEGRADED_ROUTE_WARNING
    assert "falla de conexión" in (degraded_route.warning or "")
    assert "aproximados" in (degraded_route.warning or "")


def test_normalize_async_database_url_creates_parent_folder(tmp_path: Path) -> None:
    db_path = tmp_path / "nested_dir" / "app.db"
    normalized = normalize_async_database_url(f"sqlite:///{db_path.as_posix()}")
    assert normalized.startswith("sqlite+aiosqlite:///")
    assert db_path.parent.exists()

    assert (
        normalize_async_database_url("postgresql://u:p@localhost/db")
        == "postgresql+asyncpg://u:p@localhost/db"
    )
    assert (
        normalize_async_database_url("postgres://u:p@localhost/db")
        == "postgresql+asyncpg://u:p@localhost/db"
    )
