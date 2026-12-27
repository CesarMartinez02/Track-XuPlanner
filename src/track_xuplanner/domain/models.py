"""Core domain models for agenda plans, alias locations, preferences, and mobility tools."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

TransportMode = Literal["walking", "cycling", "driving", "transit"]
PlanCategory = Literal["daily", "meeting", "event", "getaway", "transit"]
PlanPriority = Literal["low", "medium", "high", "critical"]
PlanStatus = Literal["scheduled", "completed", "cancelled"]
RouteProviderName = Literal["openrouteservice", "osrm", "haversine-fallback"]
DocumentType = Literal["pdf", "text"]
ReservationKind = Literal[
    "flight",
    "train_bus",
    "hotel",
    "restaurant",
    "event_ticket",
    "insurance_policy",
    "other",
]
IndexingMode = Literal["hybrid", "lexical-fallback"]
MetadataExtractionSource = Literal["gemini", "heuristic-fallback"]

DEGRADED_ROUTE_WARNING = (
    "Aviso: La información no está actualizada debido a una falla de conexión con el "
    "proveedor de rutas; la ruta, la distancia y el tiempo estimados son aproximados."
)
NO_DOCUMENT_EVIDENCE_RESPONSE = "no consta en tus documentos"
DEGRADED_RAG_WARNING = (
    "Aviso: Respuesta generada en modo local extractivo sin conexión al modelo Gemini; "
    "el resultado se basa en coincidencia léxica y citas directas de tus documentos."
)


def normalize_alias_key(alias: str) -> str:
    """Produce a canonical case-insensitive lookup key for a saved location alias."""
    cleaned = " ".join(alias.strip().split())
    if not cleaned:
        raise ValueError("Location alias cannot be empty.")
    return cleaned.casefold()


def clean_alias_display(alias: str) -> str:
    """Normalize whitespace while preserving user casing for display."""
    cleaned = " ".join(alias.strip().split())
    if not cleaned:
        raise ValueError("Location alias cannot be empty.")
    return cleaned


def ensure_utc(dt: datetime) -> datetime:
    """Normalize naive datetimes as UTC and convert timezone-aware datetimes to UTC."""
    if dt.tzinfo is None:
        return dt.replace(tzinfo=UTC)
    return dt.astimezone(UTC)


class Coordinates(BaseModel):
    """Geographic WGS84 coordinates resolved strictly inside backend boundaries."""

    model_config = ConfigDict(frozen=True)

    latitude: float = Field(..., ge=-90.0, le=90.0)
    longitude: float = Field(..., ge=-180.0, le=180.0)


class SavedLocation(BaseModel):
    """User-registered frequent place identified by alias (RF-02)."""

    model_config = ConfigDict(frozen=True)

    id: str
    alias: str = Field(..., min_length=1, max_length=64)
    latitude: float = Field(..., ge=-90.0, le=90.0)
    longitude: float = Field(..., ge=-180.0, le=180.0)
    address_private: str | None = Field(default=None, max_length=300)
    created_at: datetime
    updated_at: datetime

    @field_validator("alias")
    @classmethod
    def _validate_alias(cls, value: str) -> str:
        return clean_alias_display(value)

    @field_validator("created_at", "updated_at")
    @classmethod
    def _normalize_timestamps(cls, value: datetime) -> datetime:
        return ensure_utc(value)

    @property
    def coordinates(self) -> Coordinates:
        """Return typed WGS84 coordinates for internal adapter invocations."""
        return Coordinates(latitude=self.latitude, longitude=self.longitude)

    def to_llm_safe_view(self) -> dict[str, str]:
        """Project location without street address or exact coordinates (privacy by design)."""
        return {
            "id": self.id,
            "alias": self.alias,
        }


class MobilityPreference(BaseModel):
    """Personal commute and trip rules stored locally (RF-03)."""

    model_config = ConfigDict(frozen=True)

    preferred_mode: TransportMode = "transit"
    arrival_buffer_minutes: int = Field(default=10, ge=0, le=180)
    max_rain_walk_minutes: int = Field(default=10, ge=0, le=120)
    rain_probability_threshold: int = Field(default=40, ge=0, le=100)
    avoid_tolls: bool = False
    accessibility_notes: str | None = Field(default=None, max_length=250)
    updated_at: datetime = Field(default_factory=lambda: datetime.now(UTC))

    @field_validator("updated_at")
    @classmethod
    def _normalize_updated_at(cls, value: datetime) -> datetime:
        return ensure_utc(value)


class Plan(BaseModel):
    """Scheduled event, daily commute, meeting, or trip segment (RF-01)."""

    model_config = ConfigDict(frozen=True)

    id: str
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
    created_at: datetime
    updated_at: datetime

    @field_validator("title")
    @classmethod
    def _clean_title(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Plan title cannot be empty.")
        return cleaned

    @field_validator("destination_alias")
    @classmethod
    def _clean_destination(cls, value: str) -> str:
        return clean_alias_display(value)

    @field_validator("origin_alias")
    @classmethod
    def _clean_origin(cls, value: str | None) -> str | None:
        if value is None or not value.strip():
            return None
        return clean_alias_display(value)

    @field_validator("start_at", "end_at", "created_at", "updated_at")
    @classmethod
    def _normalize_datetimes(cls, value: datetime) -> datetime:
        return ensure_utc(value)

    @model_validator(mode="after")
    def _check_time_range(self) -> Plan:
        if self.end_at <= self.start_at:
            raise ValueError("end_at must be strictly later than start_at.")
        return self

    def to_llm_safe_view(self) -> dict[str, Any]:
        """Serialize plan metadata using location aliases only (zero raw coordinates/addresses)."""
        return {
            "id": self.id,
            "title": self.title,
            "category": self.category,
            "start_at": self.start_at.isoformat(),
            "end_at": self.end_at.isoformat(),
            "origin_alias": self.origin_alias,
            "destination_alias": self.destination_alias,
            "transport_mode": self.transport_mode,
            "priority": self.priority,
            "status": self.status,
            "notes": self.notes,
        }


class HourlyWeatherPoint(BaseModel):
    """Single hourly meteorological observation/forecast point."""

    model_config = ConfigDict(frozen=True)

    timestamp: datetime
    temperature_c: float
    precipitation_probability: int = Field(..., ge=0, le=100)
    precipitation_mm: float = Field(..., ge=0.0)
    weather_code: int
    wind_speed_kmh: float = Field(..., ge=0.0)
    is_rain_risk: bool

    @field_validator("timestamp")
    @classmethod
    def _normalize_ts(cls, value: datetime) -> datetime:
        return ensure_utc(value)


class WeatherForecast(BaseModel):
    """Hourly weather forecast window centered on a target departure/arrival time (RF-07)."""

    model_config = ConfigDict(frozen=True)

    location_alias: str | None = None
    target_time: datetime
    summary_point: HourlyWeatherPoint
    hourly: list[HourlyWeatherPoint]
    provider: str = "open-meteo"

    @field_validator("target_time")
    @classmethod
    def _normalize_target(cls, value: datetime) -> datetime:
        return ensure_utc(value)


class RouteEstimate(BaseModel):
    """Estimated travel distance and duration, supporting explicit degraded fallback (RF-08)."""

    model_config = ConfigDict(frozen=True)

    origin_alias: str | None = None
    destination_alias: str | None = None
    mode: TransportMode
    distance_km: float = Field(..., ge=0.0)
    duration_minutes: float = Field(..., ge=0.0)
    provider: RouteProviderName
    degraded: bool = False
    warning: str | None = None

    @model_validator(mode="after")
    def _ensure_warning_when_degraded(self) -> RouteEstimate:
        if self.degraded and not self.warning:
            object.__setattr__(self, "warning", DEGRADED_ROUTE_WARNING)
        return self


# ---------------------------------------------------------------------------
# Phase 3: Document Vault & RAG Models
# ---------------------------------------------------------------------------


class ExtractedTicketMetadata(BaseModel):
    """Structured reservation/ticket fields extracted during document ingestion (`RF-05`)."""

    model_config = ConfigDict(frozen=True)

    reservation_kind: ReservationKind = "other"
    provider_name: str | None = Field(default=None, max_length=160)
    event_date_iso: str | None = Field(default=None, max_length=64)
    location_label: str | None = Field(default=None, max_length=160)
    cancellation_policy: str | None = Field(default=None, max_length=500)
    check_in_or_tolerance: str | None = Field(default=None, max_length=500)
    extraction_source: MetadataExtractionSource = "heuristic-fallback"


class VaultDocument(BaseModel):
    """Indexed user reservation, ticket, pass, or policy document (`RF-04`, `RF-05`)."""

    model_config = ConfigDict(frozen=True)

    id: str
    filename: str = Field(..., min_length=1, max_length=200)
    document_type: DocumentType
    content_type: str
    size_bytes: int = Field(..., ge=1)
    sha256_hash: str
    chunk_count: int = Field(..., ge=1)
    indexing_mode: IndexingMode
    injection_detected: bool = False
    metadata: ExtractedTicketMetadata = Field(default_factory=ExtractedTicketMetadata)
    created_at: datetime

    @field_validator("created_at")
    @classmethod
    def _normalize_created_at(cls, value: datetime) -> datetime:
        return ensure_utc(value)


class DocumentChunk(BaseModel):
    """Searchable document fragment carrying both local text and PII-redacted text."""

    model_config = ConfigDict(frozen=True)

    id: str
    document_id: str
    filename: str
    chunk_index: int = Field(..., ge=0)
    page_number: int | None = Field(default=None, ge=1)
    text: str = Field(..., min_length=1)
    redacted_text: str = Field(..., min_length=1)


class ScoredChunk(BaseModel):
    """Retrieved document chunk paired with hybrid/lexical relevance scores."""

    model_config = ConfigDict(frozen=True)

    chunk: DocumentChunk
    score: float
    semantic_score: float = 0.0
    lexical_score: float = 0.0


class DocumentCitation(BaseModel):
    """Verifiable source citation pointing to a specific document fragment (`RF-06`)."""

    model_config = ConfigDict(frozen=True)

    document_id: str
    filename: str
    chunk_id: str
    chunk_index: int
    page_number: int | None = None
    excerpt: str
    score: float


class RagAnswer(BaseModel):
    """Grounded RAG answer with mandatory citations or explicit non-existence notice (`RF-06`)."""

    model_config = ConfigDict(frozen=True)

    answer: str
    found_in_documents: bool
    citations: list[DocumentCitation]
    indexing_mode: IndexingMode
    degraded: bool = False
    warning: str | None = None

    @model_validator(mode="after")
    def _ensure_degraded_rag_warning(self) -> RagAnswer:
        if self.degraded and not self.warning:
            object.__setattr__(self, "warning", DEGRADED_RAG_WARNING)
        return self
