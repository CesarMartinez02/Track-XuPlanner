"""Hexagonal ports (protocols) and sanitized exceptions for domain, persistence, and providers."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Literal, Protocol, runtime_checkable

from track_xuplanner.domain.models import (
    Coordinates,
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

ModelTier = Literal["agent", "light"]


# ---------------------------------------------------------------------------
# Domain & Persistence Exceptions
# ---------------------------------------------------------------------------


class DomainError(Exception):
    """Base exception for business rule or persistence constraint violations."""


class EntityNotFoundError(DomainError):
    """Raised when a requested plan or saved location does not exist."""


class EntityConflictError(DomainError):
    """Raised when creating or updating an entity violates uniqueness or referential rules."""


class DomainValidationError(DomainError):
    """Raised when domain invariants fail validation."""


# ---------------------------------------------------------------------------
# External Tool & LLM Exceptions
# ---------------------------------------------------------------------------


class ExternalToolError(Exception):
    """Sanitized exception representing an external mobility API failure."""

    def __init__(
        self,
        message: str,
        *,
        status_code: int | None = None,
        retryable: bool = False,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.retryable = retryable


class WeatherProviderError(ExternalToolError):
    """Raised when the weather forecast service fails after retries."""


class RouteProviderError(ExternalToolError):
    """Raised when a routing service fails and fallback is disabled or invalid."""


class LLMProviderError(Exception):
    """Sanitized domain exception representing an upstream LLM provider failure."""

    def __init__(
        self,
        message: str,
        *,
        status_code: int | None = None,
        retryable: bool = False,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.retryable = retryable


class LLMAuthenticationError(LLMProviderError):
    """Raised when the upstream LLM provider rejects the supplied API key (401/403)."""


class LLMRateLimitError(LLMProviderError):
    """Raised when the upstream LLM provider throttles requests (429)."""


class LLMTimeoutError(LLMProviderError):
    """Raised when an upstream LLM call exceeds the configured timeout."""


# ---------------------------------------------------------------------------
# AI / LLM DTOs & Port
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class TokenUsage:
    """Normalized token accounting metadata without prompt/response payload retention."""

    input_tokens: int = 0
    output_tokens: int = 0
    thought_tokens: int = 0
    total_tokens: int = 0


@dataclass(frozen=True, slots=True)
class LLMGenerationResult:
    """Normalized result returned by an LLM text/interaction call."""

    text: str
    model: str
    latency_ms: float
    stored: bool
    usage: TokenUsage = field(default_factory=TokenUsage)


@dataclass(frozen=True, slots=True)
class EmbeddingResult:
    """Normalized vector embeddings returned by an embedding model."""

    embeddings: list[list[float]]
    model: str
    latency_ms: float


@runtime_checkable
class LLMClient(Protocol):
    """Port interface for LLM text generation and vector embeddings."""

    async def generate_text(
        self,
        prompt: str | list[dict[str, Any]],
        *,
        tier: ModelTier = "agent",
        system_instruction: str | None = None,
        max_output_tokens: int | None = None,
    ) -> LLMGenerationResult:
        """Execute a privacy-safe interaction against the configured LLM tier."""
        ...

    async def embed_texts(
        self,
        texts: Sequence[str],
        *,
        output_dimensionality: int | None = None,
    ) -> EmbeddingResult:
        """Compute vector embeddings for one or more text segments."""
        ...


# ---------------------------------------------------------------------------
# Persistence Ports (Phase 2)
# ---------------------------------------------------------------------------


@runtime_checkable
class LocationRepository(Protocol):
    """Repository port for user-defined location aliases (`RF-02`)."""

    async def create(
        self,
        *,
        alias: str,
        latitude: float,
        longitude: float,
        address_private: str | None = None,
    ) -> SavedLocation: ...

    async def list_all(self) -> list[SavedLocation]: ...

    async def get_by_alias(self, alias: str) -> SavedLocation | None: ...

    async def update_by_alias(
        self,
        alias: str,
        *,
        new_alias: str | None = None,
        latitude: float | None = None,
        longitude: float | None = None,
        address_private: str | None = None,
        update_address: bool = False,
    ) -> SavedLocation: ...

    async def delete_by_alias(self, alias: str) -> None: ...


@runtime_checkable
class PreferenceRepository(Protocol):
    """Repository port for personal mobility preferences (`RF-03`)."""

    async def get(self) -> MobilityPreference: ...

    async def save(
        self,
        *,
        preferred_mode: TransportMode,
        arrival_buffer_minutes: int,
        max_rain_walk_minutes: int,
        rain_probability_threshold: int,
        avoid_tolls: bool,
        accessibility_notes: str | None = None,
    ) -> MobilityPreference: ...


@runtime_checkable
class PlanRepository(Protocol):
    """Repository port for agenda plans and trip events (`RF-01`)."""

    async def create(
        self,
        *,
        title: str,
        category: PlanCategory,
        start_at: datetime,
        end_at: datetime,
        destination_alias: str,
        origin_alias: str | None = None,
        transport_mode: TransportMode | None = None,
        priority: PlanPriority = "medium",
        status: PlanStatus = "scheduled",
        notes: str | None = None,
    ) -> Plan: ...

    async def get_by_id(self, plan_id: str) -> Plan | None: ...

    async def list_plans(
        self,
        *,
        start_from: datetime | None = None,
        end_until: datetime | None = None,
        status: PlanStatus | None = None,
        category: PlanCategory | None = None,
    ) -> list[Plan]: ...

    async def update(
        self,
        plan_id: str,
        *,
        updates: dict[str, Any],
    ) -> Plan: ...

    async def delete(self, plan_id: str) -> None: ...


# ---------------------------------------------------------------------------
# External Mobility Tool Ports (Phase 2)
# ---------------------------------------------------------------------------


@runtime_checkable
class WeatherProvider(Protocol):
    """Port for hourly meteorological forecasts (`RF-07`)."""

    async def get_forecast(
        self,
        coords: Coordinates,
        target_time: datetime,
        *,
        window_hours: int = 3,
        rain_probability_threshold: int = 40,
        location_alias: str | None = None,
    ) -> WeatherForecast: ...


@runtime_checkable
class RouteProvider(Protocol):
    """Port for travel time and distance estimation (`RF-08`)."""

    async def estimate_route(
        self,
        origin: Coordinates,
        destination: Coordinates,
        *,
        mode: TransportMode = "driving",
        origin_alias: str | None = None,
        destination_alias: str | None = None,
    ) -> RouteEstimate: ...
