"""Hexagonal ports (protocols) and sanitized exceptions for domain, persistence, and providers."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Literal, Protocol, runtime_checkable

from track_xuplanner.domain.models import (
    Coordinates,
    DocumentChunk,
    IndexingMode,
    MobilityPreference,
    Plan,
    PlanActionProposal,
    PlanCategory,
    PlanPriority,
    PlanStatus,
    ProposalStatus,
    RouteEstimate,
    SavedLocation,
    ScoredChunk,
    TransportMode,
    VaultDocument,
    WeatherForecast,
)

ModelTier = Literal["agent", "light"]
ToolChoiceMode = Literal["auto", "any", "none"]


# ---------------------------------------------------------------------------
# Domain, Persistence & Document Vault Exceptions
# ---------------------------------------------------------------------------


class DomainError(Exception):
    """Base exception for business rule or persistence constraint violations."""


class EntityNotFoundError(DomainError):
    """Raised when a requested plan, saved location, or document does not exist."""


class EntityConflictError(DomainError):
    """Raised when creating or updating an entity violates uniqueness or referential rules."""


class DomainValidationError(DomainError):
    """Raised when domain invariants fail validation."""


class DocumentVaultError(DomainError):
    """Base exception for document upload, validation, and guardrail rejections."""


class UploadTooLargeError(DocumentVaultError):
    """Raised when an uploaded file exceeds `MAX_UPLOAD_SIZE_MB` (`RSEC-08`)."""


class UnsupportedMediaTypeError(DocumentVaultError):
    """Raised when an uploaded file fails extension or magic-byte MIME verification (`RSEC-08`)."""


class InvalidUploadError(DocumentVaultError):
    """Raised when an uploaded file is empty, malformed, encrypted, or unsafe (`RSEC-08`)."""


class UnauthorizedToolError(DomainError):
    """Raised when an agent attempts to execute a tool outside the allowlist (`RSEC-10`)."""


class RateLimitExceededError(DomainError):
    """Raised when a client exceeds `RATE_LIMIT_PER_MINUTE` on AI endpoints (`RSEC-11`)."""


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


@dataclass(frozen=True, slots=True)
class ToolDefinition:
    """Typed declaration of an allowlisted function tool exposed to Gemini Interactions API."""

    name: str
    description: str
    parameters_json_schema: dict[str, Any]

    def to_interaction_tool_param(self) -> dict[str, Any]:
        """Serialize declaration to Interactions API `Function` tool schema."""
        return {
            "type": "function",
            "name": self.name,
            "description": self.description,
            "parameters": self.parameters_json_schema,
        }


@dataclass(frozen=True, slots=True)
class LLMToolCall:
    """Normalized `function_call` step requested by the model."""

    call_id: str
    name: str
    arguments: dict[str, Any]


@dataclass(frozen=True, slots=True)
class LLMToolResult:
    """Sanitized result of executing an allowlisted local tool."""

    call_id: str
    name: str
    result_json: str
    is_error: bool = False

    def to_interaction_step_param(self) -> dict[str, Any]:
        """Serialize result to Interactions API `FunctionResultStepParam` dictionary."""
        return {
            "type": "function_result",
            "call_id": self.call_id,
            "name": self.name,
            "result": self.result_json,
            "is_error": self.is_error,
        }


@dataclass(frozen=True, slots=True)
class LLMInteractionTurn:
    """Result of a stateless (`store=False`) model interaction turn with optional tool calls."""

    text: str
    tool_calls: tuple[LLMToolCall, ...]
    raw_steps: tuple[dict[str, Any], ...]
    model: str
    latency_ms: float
    stored: bool
    usage: TokenUsage = field(default_factory=TokenUsage)

    @property
    def has_tool_calls(self) -> bool:
        """Return True when the model requested one or more function calls."""
        return bool(self.tool_calls)


def build_user_input_step(text: str) -> dict[str, Any]:
    """Create a stateless Interactions API `user_input` step dictionary."""
    if not text.strip():
        raise ValueError("User input step text cannot be empty.")
    return {
        "type": "user_input",
        "content": [{"type": "text", "text": text}],
    }


def build_stateless_continuation_input(
    prior_input_steps: Sequence[dict[str, Any]],
    model_turn: LLMInteractionTurn,
    tool_results: Sequence[LLMToolResult],
) -> list[dict[str, Any]]:
    """Assemble stateless multi-turn history without server-side `previous_interaction_id`."""
    if not prior_input_steps:
        raise ValueError("prior_input_steps must contain at least the initial user_input step.")
    if not tool_results:
        raise ValueError("tool_results cannot be empty when continuing a tool-calling turn.")

    history: list[dict[str, Any]] = list(prior_input_steps)
    history.extend(model_turn.raw_steps)
    history.extend(res.to_interaction_step_param() for res in tool_results)
    return history


@runtime_checkable
class LLMClient(Protocol):
    """Port interface for LLM text generation, stateless tool calling, and vector embeddings."""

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

    async def run_interaction_turn(
        self,
        input_payload: str | Sequence[dict[str, Any]],
        *,
        tier: ModelTier = "agent",
        system_instruction: str | None = None,
        tools: Sequence[ToolDefinition] | None = None,
        response_json_schema: dict[str, Any] | None = None,
        tool_choice: ToolChoiceMode | None = None,
        max_output_tokens: int | None = None,
    ) -> LLMInteractionTurn:
        """Execute a stateless (`store=False`) agentic turn supporting tools and JSON schema."""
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
# Persistence Ports (Phase 2 & Phase 3)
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


@runtime_checkable
class DocumentRepository(Protocol):
    """Repository port for ingested reservation/ticket document metadata (`RF-04`, `RF-05`)."""

    async def save_document(
        self,
        document: VaultDocument,
        *,
        storage_filename: str,
    ) -> VaultDocument: ...

    async def list_documents(self) -> list[VaultDocument]: ...

    async def get_document(self, document_id: str) -> VaultDocument | None: ...

    async def update_indexing_mode(
        self,
        document_id: str,
        *,
        indexing_mode: IndexingMode,
    ) -> None: ...

    async def delete_document(self, document_id: str) -> str: ...


@runtime_checkable
class VectorStore(Protocol):
    """Port for hybrid semantic + lexical chunk indexing and retrieval (`RF-05`, `RF-06`)."""

    async def upsert_chunks(
        self,
        chunks: Sequence[DocumentChunk],
        *,
        embeddings: Sequence[Sequence[float]] | None = None,
    ) -> None: ...

    async def list_chunks_without_embeddings(
        self,
        *,
        document_ids: Sequence[str] | None = None,
    ) -> list[DocumentChunk]: ...

    async def backfill_embeddings(
        self,
        chunk_embeddings: Mapping[str, Sequence[float]],
    ) -> set[str]: ...

    async def search(
        self,
        query_text: str,
        *,
        query_embedding: Sequence[float] | None = None,
        top_k: int = 4,
        document_ids: Sequence[str] | None = None,
    ) -> list[ScoredChunk]: ...

    async def delete_by_document_id(self, document_id: str) -> None: ...


@runtime_checkable
class ActionProposalRepository(Protocol):
    """Repository port for Human-in-the-Loop plan modification proposals (`RF-11`)."""

    async def create(self, proposal: PlanActionProposal) -> PlanActionProposal: ...

    async def get_by_id(self, proposal_id: str) -> PlanActionProposal | None: ...

    async def list_proposals(
        self,
        *,
        status: ProposalStatus | None = None,
    ) -> list[PlanActionProposal]: ...

    async def resolve(
        self,
        proposal_id: str,
        *,
        status: Literal["confirmed", "rejected"],
    ) -> PlanActionProposal: ...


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
