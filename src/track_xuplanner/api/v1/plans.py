"""REST v1 endpoints for saved locations, preferences, agenda plans, and mobility tools."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Annotated

from fastapi import APIRouter, Depends, Query, Response, status
from pydantic import BaseModel, Field

from track_xuplanner.api.deps import (
    get_location_repository,
    get_plan_repository,
    get_preference_repository,
    get_route_provider,
    get_weather_provider,
)
from track_xuplanner.domain.models import (
    MobilityPreference,
    Plan,
    PlanCategory,
    PlanPriority,
    PlanStatus,
    RouteEstimate,
    SavedLocation,
    TransportMode,
    WeatherForecast,
)
from track_xuplanner.domain.ports import (
    EntityNotFoundError,
    LocationRepository,
    PlanRepository,
    PreferenceRepository,
    RouteProvider,
    WeatherProvider,
)

router = APIRouter()
locations_router = APIRouter(prefix="/locations", tags=["locations"])
preferences_router = APIRouter(prefix="/preferences", tags=["preferences"])
plans_router = APIRouter(prefix="/plans", tags=["plans"])
mobility_router = APIRouter(prefix="/mobility", tags=["mobility"])


# ---------------------------------------------------------------------------
# Request Schemas
# ---------------------------------------------------------------------------


class LocationCreateRequest(BaseModel):
    """Payload to register a frequent place under a safe alias (`RF-02`)."""

    alias: str = Field(..., min_length=1, max_length=64, examples=["Casa", "Oficina"])
    latitude: float = Field(..., ge=-90.0, le=90.0)
    longitude: float = Field(..., ge=-180.0, le=180.0)
    address_private: str | None = Field(default=None, max_length=300)


class LocationUpdateRequest(BaseModel):
    """Partial update payload for a saved location."""

    alias: str | None = Field(default=None, min_length=1, max_length=64)
    latitude: float | None = Field(default=None, ge=-90.0, le=90.0)
    longitude: float | None = Field(default=None, ge=-180.0, le=180.0)
    address_private: str | None = Field(default=None, max_length=300)


class PreferenceUpsertRequest(BaseModel):
    """Payload to save personal commute and trip preferences (`RF-03`)."""

    preferred_mode: TransportMode = "transit"
    arrival_buffer_minutes: int = Field(default=10, ge=0, le=180)
    max_rain_walk_minutes: int = Field(default=10, ge=0, le=120)
    rain_probability_threshold: int = Field(default=40, ge=0, le=100)
    avoid_tolls: bool = False
    accessibility_notes: str | None = Field(default=None, max_length=250)


class PlanCreateRequest(BaseModel):
    """Payload to schedule a daily plan, meeting, event, or trip leg (`RF-01`)."""

    title: str = Field(..., min_length=1, max_length=160)
    category: PlanCategory = "daily"
    start_at: datetime
    end_at: datetime
    origin_alias: str | None = Field(default=None, max_length=64)
    destination_alias: str = Field(..., min_length=1, max_length=64)
    transport_mode: TransportMode | None = None
    priority: PlanPriority = "medium"
    status: PlanStatus = "scheduled"
    notes: str | None = Field(default=None, max_length=1000)


class PlanUpdateRequest(BaseModel):
    """Partial update payload for an existing agenda plan."""

    title: str | None = Field(default=None, min_length=1, max_length=160)
    category: PlanCategory | None = None
    start_at: datetime | None = None
    end_at: datetime | None = None
    origin_alias: str | None = Field(default=None, max_length=64)
    destination_alias: str | None = Field(default=None, min_length=1, max_length=64)
    transport_mode: TransportMode | None = None
    priority: PlanPriority | None = None
    status: PlanStatus | None = None
    notes: str | None = Field(default=None, max_length=1000)


# ---------------------------------------------------------------------------
# Saved Locations Endpoints (`/api/v1/locations`)
# ---------------------------------------------------------------------------


@locations_router.post(
    "",
    response_model=SavedLocation,
    status_code=status.HTTP_201_CREATED,
    summary="Register a saved location alias",
)
async def create_location(
    payload: LocationCreateRequest,
    repo: Annotated[LocationRepository, Depends(get_location_repository)],
) -> SavedLocation:
    """Register a frequent place by alias so private street addresses stay local (`RF-02`)."""
    return await repo.create(
        alias=payload.alias,
        latitude=payload.latitude,
        longitude=payload.longitude,
        address_private=payload.address_private,
    )


@locations_router.get(
    "",
    response_model=list[SavedLocation],
    summary="List all saved location aliases",
)
async def list_locations(
    repo: Annotated[LocationRepository, Depends(get_location_repository)],
) -> list[SavedLocation]:
    """Return all registered frequent locations ordered alphabetically by alias."""
    return await repo.list_all()


@locations_router.get(
    "/{alias}",
    response_model=SavedLocation,
    summary="Get a saved location by alias",
)
async def get_location(
    alias: str,
    repo: Annotated[LocationRepository, Depends(get_location_repository)],
) -> SavedLocation:
    """Lookup a saved location by case-insensitive alias."""
    found = await repo.get_by_alias(alias)
    if found is None:
        raise EntityNotFoundError(f"Saved location '{alias}' was not found.")
    return found


@locations_router.patch(
    "/{alias}",
    response_model=SavedLocation,
    summary="Update a saved location alias or coordinates",
)
async def update_location(
    alias: str,
    payload: LocationUpdateRequest,
    repo: Annotated[LocationRepository, Depends(get_location_repository)],
) -> SavedLocation:
    """Partially update a saved location (cascading alias renames to plans)."""
    return await repo.update_by_alias(
        alias,
        new_alias=payload.alias,
        latitude=payload.latitude,
        longitude=payload.longitude,
        address_private=payload.address_private,
        update_address="address_private" in payload.model_fields_set,
    )


@locations_router.delete(
    "/{alias}",
    status_code=status.HTTP_204_NO_CONTENT,
    summary="Delete a saved location alias",
)
async def delete_location(
    alias: str,
    repo: Annotated[LocationRepository, Depends(get_location_repository)],
) -> Response:
    """Delete a saved location if not referenced by active scheduled plans."""
    await repo.delete_by_alias(alias)
    return Response(status_code=status.HTTP_204_NO_CONTENT)


# ---------------------------------------------------------------------------
# Mobility Preferences Endpoints (`/api/v1/preferences`)
# ---------------------------------------------------------------------------


@preferences_router.get(
    "",
    response_model=MobilityPreference,
    summary="Get personal mobility preferences",
)
async def get_preferences(
    repo: Annotated[PreferenceRepository, Depends(get_preference_repository)],
) -> MobilityPreference:
    """Return stored user mobility preferences or safe defaults (`RF-03`)."""
    return await repo.get()


@preferences_router.put(
    "",
    response_model=MobilityPreference,
    summary="Update personal mobility preferences",
)
async def save_preferences(
    payload: PreferenceUpsertRequest,
    repo: Annotated[PreferenceRepository, Depends(get_preference_repository)],
) -> MobilityPreference:
    """Create or replace personal commute and weather tolerance preferences (`RF-03`)."""
    return await repo.save(
        preferred_mode=payload.preferred_mode,
        arrival_buffer_minutes=payload.arrival_buffer_minutes,
        max_rain_walk_minutes=payload.max_rain_walk_minutes,
        rain_probability_threshold=payload.rain_probability_threshold,
        avoid_tolls=payload.avoid_tolls,
        accessibility_notes=payload.accessibility_notes,
    )


# ---------------------------------------------------------------------------
# Agenda Plans CRUD Endpoints (`/api/v1/plans`)
# ---------------------------------------------------------------------------


@plans_router.post(
    "",
    response_model=Plan,
    status_code=status.HTTP_201_CREATED,
    summary="Create a new agenda plan or trip event",
)
async def create_plan(
    payload: PlanCreateRequest,
    repo: Annotated[PlanRepository, Depends(get_plan_repository)],
) -> Plan:
    """Schedule a new plan referencing origin/destination aliases (`RF-01`)."""
    return await repo.create(
        title=payload.title,
        category=payload.category,
        start_at=payload.start_at,
        end_at=payload.end_at,
        origin_alias=payload.origin_alias,
        destination_alias=payload.destination_alias,
        transport_mode=payload.transport_mode,
        priority=payload.priority,
        status=payload.status,
        notes=payload.notes,
    )


@plans_router.get(
    "",
    response_model=list[Plan],
    summary="List agenda plans with optional filters",
)
async def list_plans(
    repo: Annotated[PlanRepository, Depends(get_plan_repository)],
    start_from: datetime | None = None,
    end_until: datetime | None = None,
    plan_status: Annotated[PlanStatus | None, Query(alias="status")] = None,
    category: PlanCategory | None = None,
) -> list[Plan]:
    """List plans ordered chronologically by `start_at`."""
    return await repo.list_plans(
        start_from=start_from,
        end_until=end_until,
        status=plan_status,
        category=category,
    )


@plans_router.get(
    "/{plan_id}",
    response_model=Plan,
    summary="Get an agenda plan by ID",
)
async def get_plan(
    plan_id: str,
    repo: Annotated[PlanRepository, Depends(get_plan_repository)],
) -> Plan:
    """Retrieve a single plan by UUID."""
    found = await repo.get_by_id(plan_id)
    if found is None:
        raise EntityNotFoundError(f"Plan '{plan_id}' was not found.")
    return found


@plans_router.patch(
    "/{plan_id}",
    response_model=Plan,
    summary="Partially update an agenda plan",
)
async def update_plan(
    plan_id: str,
    payload: PlanUpdateRequest,
    repo: Annotated[PlanRepository, Depends(get_plan_repository)],
) -> Plan:
    """Apply partial updates to an existing plan and revalidate domain invariants."""
    changes = payload.model_dump(exclude_unset=True)
    return await repo.update(plan_id, updates=changes)


@plans_router.delete(
    "/{plan_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    summary="Delete an agenda plan",
)
async def delete_plan(
    plan_id: str,
    repo: Annotated[PlanRepository, Depends(get_plan_repository)],
) -> Response:
    """Delete an existing plan by UUID."""
    await repo.delete(plan_id)
    return Response(status_code=status.HTTP_204_NO_CONTENT)


# ---------------------------------------------------------------------------
# Real-Time Mobility Condition Endpoints (`/api/v1/mobility`)
# ---------------------------------------------------------------------------


@mobility_router.get(
    "/weather",
    response_model=WeatherForecast,
    summary="Query hourly weather forecast for a saved location alias",
)
async def get_location_weather(
    location_alias: Annotated[str, Query(min_length=1, max_length=64)],
    location_repo: Annotated[LocationRepository, Depends(get_location_repository)],
    pref_repo: Annotated[PreferenceRepository, Depends(get_preference_repository)],
    weather_provider: Annotated[WeatherProvider, Depends(get_weather_provider)],
    target_time: datetime | None = None,
    window_hours: Annotated[int, Query(ge=1, le=24)] = 3,
) -> WeatherForecast:
    """Resolve `location_alias` internally and query Open-Meteo hourly forecast (`RF-07`)."""
    saved_loc = await location_repo.get_by_alias(location_alias)
    if saved_loc is None:
        raise EntityNotFoundError(f"Saved location '{location_alias}' was not found.")

    prefs = await pref_repo.get()
    effective_time = target_time or datetime.now(UTC)
    return await weather_provider.get_forecast(
        saved_loc.coordinates,
        effective_time,
        window_hours=window_hours,
        rain_probability_threshold=prefs.rain_probability_threshold,
        location_alias=saved_loc.alias,
    )


@mobility_router.get(
    "/route",
    response_model=RouteEstimate,
    summary="Estimate travel duration and distance between two saved location aliases",
)
async def get_alias_route(
    origin_alias: Annotated[str, Query(min_length=1, max_length=64)],
    destination_alias: Annotated[str, Query(min_length=1, max_length=64)],
    location_repo: Annotated[LocationRepository, Depends(get_location_repository)],
    pref_repo: Annotated[PreferenceRepository, Depends(get_preference_repository)],
    route_provider: Annotated[RouteProvider, Depends(get_route_provider)],
    mode: TransportMode | None = None,
) -> RouteEstimate:
    """Resolve origin/destination aliases and estimate route with degraded fallback (`RF-08`)."""
    origin_loc = await location_repo.get_by_alias(origin_alias)
    if origin_loc is None:
        raise EntityNotFoundError(f"Origin location '{origin_alias}' was not found.")

    dest_loc = await location_repo.get_by_alias(destination_alias)
    if dest_loc is None:
        raise EntityNotFoundError(f"Destination location '{destination_alias}' was not found.")

    effective_mode = mode
    if effective_mode is None:
        prefs = await pref_repo.get()
        effective_mode = prefs.preferred_mode

    return await route_provider.estimate_route(
        origin_loc.coordinates,
        dest_loc.coordinates,
        mode=effective_mode,
        origin_alias=origin_loc.alias,
        destination_alias=dest_loc.alias,
    )


router.include_router(locations_router)
router.include_router(preferences_router)
router.include_router(plans_router)
router.include_router(mobility_router)
