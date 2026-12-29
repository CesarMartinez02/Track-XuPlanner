"""Sanitized AI Ops observability: OpenTelemetry spans and in-memory operational metrics."""

from __future__ import annotations

import math
from collections import deque
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from threading import Lock

from opentelemetry import trace
from pydantic import BaseModel, ConfigDict, Field

from track_xuplanner.core.logging import get_trace_id
from track_xuplanner.domain.models import AgentExecutionTrace
from track_xuplanner.domain.ports import TokenUsage

_TRACER = trace.get_tracer("track_xuplanner")
_FORBIDDEN_ATTR_SUBSTRINGS = (
    "secret",
    "api_key",
    "apikey",
    "authorization",
    "password",
    "prompt_text",
    "raw_text",
    "address",
)

ScalarAttr = str | int | float | bool


def _is_safe_attribute_key(key: str) -> bool:
    low = key.casefold()
    return not any(blocked in low for blocked in _FORBIDDEN_ATTR_SUBSTRINGS)


@contextmanager
def trace_operation(
    span_name: str,
    *,
    attributes: Mapping[str, ScalarAttr] | None = None,
) -> Iterator[trace.Span]:
    """Emit an OpenTelemetry span carrying strictly non-sensitive scalar metadata (`RNF-04`)."""
    with _TRACER.start_as_current_span(span_name) as span:
        span.set_attribute("track_xuplanner.trace_id", get_trace_id())
        if attributes:
            for key, val in attributes.items():
                if _is_safe_attribute_key(key):
                    span.set_attribute(f"track_xuplanner.{key}", val)
        yield span


def _compute_avg_and_p95(samples: deque[float]) -> tuple[float, float]:
    if not samples:
        return (0.0, 0.0)
    ordered = sorted(samples)
    avg = round(sum(ordered) / len(ordered), 2)
    idx = min(len(ordered) - 1, max(0, math.ceil(0.95 * len(ordered)) - 1))
    p95 = round(ordered[idx], 2)
    return (avg, p95)


class ToolObservabilityStats(BaseModel):
    """Aggregated latency and reliability counters for an allowlisted tool (`RNF-04`)."""

    model_config = ConfigDict(frozen=True)

    tool_name: str
    invocations: int = Field(default=0, ge=0)
    failures: int = Field(default=0, ge=0)
    degraded_calls: int = Field(default=0, ge=0)
    avg_latency_ms: float = Field(default=0.0, ge=0.0)
    p95_latency_ms: float = Field(default=0.0, ge=0.0)


class ObservabilitySnapshot(BaseModel):
    """Zero-PII operational telemetry snapshot exposed by `/api/v1/health/metrics`."""

    model_config = ConfigDict(frozen=True)

    agent_runs_total: int = 0
    agent_degraded_runs: int = 0
    rag_queries_total: int = 0
    rag_degraded_queries: int = 0
    documents_ingested_total: int = 0
    tokens_input_total: int = 0
    tokens_output_total: int = 0
    tokens_thought_total: int = 0
    tokens_total: int = 0
    agent_avg_latency_ms: float = 0.0
    agent_p95_latency_ms: float = 0.0
    prompt_version_counts: dict[str, int] = Field(default_factory=dict)
    tools: dict[str, ToolObservabilityStats] = Field(default_factory=dict)
    recent_traces: list[AgentExecutionTrace] = Field(default_factory=list)


class _MutableToolBucket:
    def __init__(self) -> None:
        self.invocations: int = 0
        self.failures: int = 0
        self.degraded_calls: int = 0
        self.latencies: deque[float] = deque(maxlen=500)


class ObservabilityRegistry:
    """Thread-safe in-memory telemetry collector holding strictly sanitized AI Ops counters."""

    def __init__(
        self,
        *,
        max_recent_traces: int = 50,
        max_latency_samples: int = 500,
    ) -> None:
        self._lock = Lock()
        self._max_recent_traces = max(1, max_recent_traces)
        self._max_latency_samples = max(10, max_latency_samples)
        self.reset()

    def reset(self) -> None:
        """Clear all accumulated metrics and recent traces."""
        with self._lock:
            self._agent_runs_total = 0
            self._agent_degraded_runs = 0
            self._rag_queries_total = 0
            self._rag_degraded_queries = 0
            self._documents_ingested_total = 0
            self._tokens_input_total = 0
            self._tokens_output_total = 0
            self._tokens_thought_total = 0
            self._tokens_total = 0
            self._agent_latencies: deque[float] = deque(maxlen=self._max_latency_samples)
            self._prompt_counts: dict[str, int] = {}
            self._tool_buckets: dict[str, _MutableToolBucket] = {}
            self._recent_traces: deque[AgentExecutionTrace] = deque(maxlen=self._max_recent_traces)

    def record_agent_run(
        self,
        trace_record: AgentExecutionTrace,
        *,
        degraded: bool,
        token_usage: TokenUsage | None = None,
    ) -> None:
        """Record a completed agent execution trace and emit an OpenTelemetry span."""
        with (
            trace_operation(
                "agent.execute",
                attributes={
                    "prompt_version": trace_record.prompt_version,
                    "steps_taken": trace_record.steps_taken,
                    "tools_count": len(trace_record.tools_invoked),
                    "total_tokens": trace_record.total_tokens,
                    "latency_ms": trace_record.total_latency_ms,
                    "degraded": degraded,
                },
            ),
            self._lock,
        ):
            self._agent_runs_total += 1
            if degraded:
                self._agent_degraded_runs += 1
            self._agent_latencies.append(trace_record.total_latency_ms)
            self._prompt_counts[trace_record.prompt_version] = (
                self._prompt_counts.get(trace_record.prompt_version, 0) + 1
            )

            if token_usage is not None:
                self._tokens_input_total += token_usage.input_tokens
                self._tokens_output_total += token_usage.output_tokens
                self._tokens_thought_total += token_usage.thought_tokens
                self._tokens_total += token_usage.total_tokens
            else:
                self._tokens_total += trace_record.total_tokens

            for metric in trace_record.tools_invoked:
                bucket = self._tool_buckets.get(metric.tool_name)
                if bucket is None:
                    bucket = _MutableToolBucket()
                    self._tool_buckets[metric.tool_name] = bucket
                bucket.invocations += 1
                if not metric.succeeded:
                    bucket.failures += 1
                if metric.degraded:
                    bucket.degraded_calls += 1
                bucket.latencies.append(metric.latency_ms)

            self._recent_traces.appendleft(trace_record)

    def record_rag_query(
        self,
        *,
        prompt_version: str,
        latency_ms: float,
        degraded: bool,
        found_in_documents: bool,
        citations_count: int,
        token_usage: TokenUsage | None = None,
    ) -> None:
        """Record a RAG document vault query and emit an OpenTelemetry span."""
        with (
            trace_operation(
                "rag.query",
                attributes={
                    "prompt_version": prompt_version,
                    "latency_ms": latency_ms,
                    "degraded": degraded,
                    "found_in_documents": found_in_documents,
                    "citations_count": citations_count,
                },
            ),
            self._lock,
        ):
            self._rag_queries_total += 1
            if degraded:
                self._rag_degraded_queries += 1
            self._prompt_counts[prompt_version] = self._prompt_counts.get(prompt_version, 0) + 1
            if token_usage is not None:
                self._tokens_input_total += token_usage.input_tokens
                self._tokens_output_total += token_usage.output_tokens
                self._tokens_thought_total += token_usage.thought_tokens
                self._tokens_total += token_usage.total_tokens

    def record_document_ingestion(
        self,
        *,
        document_type: str,
        chunk_count: int,
        indexing_mode: str,
        injection_detected: bool,
        latency_ms: float,
    ) -> None:
        """Record a vault document ingestion operation and emit an OpenTelemetry span."""
        with (
            trace_operation(
                "rag.ingest",
                attributes={
                    "document_type": document_type,
                    "chunk_count": chunk_count,
                    "indexing_mode": indexing_mode,
                    "injection_detected": injection_detected,
                    "latency_ms": latency_ms,
                },
            ),
            self._lock,
        ):
            self._documents_ingested_total += 1

    def snapshot(self) -> ObservabilitySnapshot:
        """Produce an immutable, JSON-serializable snapshot of all collected metrics."""
        with self._lock:
            avg_lat, p95_lat = _compute_avg_and_p95(self._agent_latencies)
            tool_stats: dict[str, ToolObservabilityStats] = {}
            for tool_name, bucket in sorted(self._tool_buckets.items()):
                t_avg, t_p95 = _compute_avg_and_p95(bucket.latencies)
                tool_stats[tool_name] = ToolObservabilityStats(
                    tool_name=tool_name,
                    invocations=bucket.invocations,
                    failures=bucket.failures,
                    degraded_calls=bucket.degraded_calls,
                    avg_latency_ms=t_avg,
                    p95_latency_ms=t_p95,
                )

            return ObservabilitySnapshot(
                agent_runs_total=self._agent_runs_total,
                agent_degraded_runs=self._agent_degraded_runs,
                rag_queries_total=self._rag_queries_total,
                rag_degraded_queries=self._rag_degraded_queries,
                documents_ingested_total=self._documents_ingested_total,
                tokens_input_total=self._tokens_input_total,
                tokens_output_total=self._tokens_output_total,
                tokens_thought_total=self._tokens_thought_total,
                tokens_total=self._tokens_total,
                agent_avg_latency_ms=avg_lat,
                agent_p95_latency_ms=p95_lat,
                prompt_version_counts=dict(sorted(self._prompt_counts.items())),
                tools=tool_stats,
                recent_traces=list(self._recent_traces),
            )


_DEFAULT_REGISTRY = ObservabilityRegistry()


def get_default_observability_registry() -> ObservabilityRegistry:
    """Return process-wide fallback `ObservabilityRegistry`."""
    return _DEFAULT_REGISTRY
