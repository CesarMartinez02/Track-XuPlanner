"""Structured JSON logging with centralized secret and PII redaction filters."""

from __future__ import annotations

import json
import logging
import re
import traceback
import uuid
from collections.abc import Sequence
from contextvars import ContextVar, Token
from datetime import UTC, datetime
from typing import Any

from pydantic import SecretStr

_trace_id_var: ContextVar[str] = ContextVar("trace_id", default="-")

# Patterns covering Google API keys, auth headers, bearer tokens, URL query keys, and basic PII
_GOOGLE_API_KEY_RE = re.compile(r"\bAIza[0-9A-Za-z\-_]{20,}\b")
_HEADER_GEMINI_KEY_RE = re.compile(
    r"(?i)\b(x-gemini-api-key|x-goog-api-key)(\s*[:=]\s*)([^\s,;\"'}\]]+)"
)
_HEADER_AUTH_RE = re.compile(
    r"(?i)\b(authorization)(\s*[:=]\s*)(?:(?:bearer|basic|apikey)\s+)?([^\s,;\"'}\]]+)"
)
_BEARER_TOKEN_RE = re.compile(r"(?i)\b(bearer)\s+([A-Za-z0-9\-._~+/]{12,}=*)")
_QUERY_API_KEY_RE = re.compile(r"(?i)\b(api_key|apikey|key)=([A-Za-z0-9\-_]{12,})")
_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_PHONE_RE = re.compile(
    r"(?<!\w)(?:\+\d{1,3}[\s.-]?)?(?:\(\d{2,4}\)|\d{2,4})[\s.-]\d{3,4}[\s.-]\d{3,4}(?!\w)"
)


def get_trace_id() -> str:
    """Return active request trace ID or '-' outside a request context."""
    return _trace_id_var.get()


def set_trace_id(trace_id: str | None = None) -> Token[str]:
    """Bind a trace ID to the current async/execution context."""
    resolved = trace_id.strip() if trace_id and trace_id.strip() else uuid.uuid4().hex
    return _trace_id_var.set(resolved)


def reset_trace_id(token: Token[str]) -> None:
    """Restore previous trace ID context."""
    _trace_id_var.reset(token)


def redact_sensitive_text(
    text: str,
    extra_secrets: Sequence[str] = (),
    *,
    redact_pii: bool = True,
) -> str:
    """Mask API keys, authorization tokens, known secrets, and optional PII from arbitrary text."""
    if not text:
        return text

    sanitized = text
    for secret in extra_secrets:
        if secret and len(secret) >= 8 and secret in sanitized:
            sanitized = sanitized.replace(secret, "[REDACTED_SECRET]")

    sanitized = _GOOGLE_API_KEY_RE.sub("[REDACTED_API_KEY]", sanitized)
    sanitized = _HEADER_GEMINI_KEY_RE.sub(r"\1\2[REDACTED_API_KEY]", sanitized)
    sanitized = _HEADER_AUTH_RE.sub(r"\1\2[REDACTED_AUTH]", sanitized)
    sanitized = _BEARER_TOKEN_RE.sub(r"\1 [REDACTED_TOKEN]", sanitized)
    sanitized = _QUERY_API_KEY_RE.sub(r"\1=[REDACTED_API_KEY]", sanitized)

    if redact_pii:
        sanitized = _EMAIL_RE.sub("[REDACTED_EMAIL]", sanitized)
        sanitized = _PHONE_RE.sub("[REDACTED_PHONE]", sanitized)

    return sanitized


def sanitize_data(
    value: Any,
    extra_secrets: Sequence[str] = (),
    *,
    redact_pii: bool = True,
) -> Any:
    """Recursively sanitize dictionaries, sequences, SecretStr, and strings."""
    if isinstance(value, SecretStr):
        return "[REDACTED_SECRET]"
    if isinstance(value, str):
        return redact_sensitive_text(value, extra_secrets=extra_secrets, redact_pii=redact_pii)
    if isinstance(value, dict):
        result: dict[Any, Any] = {}
        for k, v in value.items():
            key_str = str(k).lower()
            if any(token in key_str for token in ("api_key", "apikey", "authorization", "secret")):
                result[k] = "[REDACTED_SECRET]"
            else:
                result[k] = sanitize_data(v, extra_secrets=extra_secrets, redact_pii=redact_pii)
        return result
    if isinstance(value, list):
        return [
            sanitize_data(item, extra_secrets=extra_secrets, redact_pii=redact_pii)
            for item in value
        ]
    if isinstance(value, tuple):
        return tuple(
            sanitize_data(item, extra_secrets=extra_secrets, redact_pii=redact_pii)
            for item in value
        )
    return value


class SensitiveDataFilter(logging.Filter):
    """Logging filter that renders and masks secrets and PII before emission."""

    def __init__(
        self,
        extra_secrets: Sequence[str] = (),
        *,
        redact_pii: bool = True,
    ) -> None:
        super().__init__()
        self._known_secrets: set[str] = {s for s in extra_secrets if s and len(s) >= 8}
        self._redact_pii = redact_pii

    def register_secret(self, secret: str | None) -> None:
        """Register an environment-backed secret value for exact-match redaction."""
        if secret and len(secret) >= 8:
            self._known_secrets.add(secret)

    def sanitize_text(self, text: str) -> str:
        """Sanitize text using this filter's active configuration."""
        return redact_sensitive_text(
            text,
            extra_secrets=tuple(self._known_secrets),
            redact_pii=self._redact_pii,
        )

    def filter(self, record: logging.LogRecord) -> bool:
        record.trace_id = get_trace_id()
        secrets_tuple = tuple(self._known_secrets)

        rendered_message = record.getMessage()
        record.msg = redact_sensitive_text(
            rendered_message,
            extra_secrets=secrets_tuple,
            redact_pii=self._redact_pii,
        )
        record.args = ()

        if record.exc_info:
            formatted_tb = "".join(traceback.format_exception(*record.exc_info))
            record.exc_text = redact_sensitive_text(
                formatted_tb,
                extra_secrets=secrets_tuple,
                redact_pii=self._redact_pii,
            )
            record.exc_info = None
        elif record.exc_text:
            record.exc_text = redact_sensitive_text(
                record.exc_text,
                extra_secrets=secrets_tuple,
                redact_pii=self._redact_pii,
            )

        return True


class StructuredJsonFormatter(logging.Formatter):
    """Single-line JSON formatter with trace_id correlation and sanitized exception output."""

    def format(self, record: logging.LogRecord) -> str:
        trace_id = getattr(record, "trace_id", None) or get_trace_id()
        payload: dict[str, Any] = {
            "timestamp": datetime.now(UTC).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "trace_id": trace_id,
            "message": record.getMessage(),
        }
        if record.exc_text:
            payload["exception"] = record.exc_text
        return json.dumps(payload, ensure_ascii=False)


def configure_logging(
    level: str = "INFO",
    extra_secrets: Sequence[str] = (),
    *,
    redact_pii: bool = True,
) -> SensitiveDataFilter:
    """Configure root structured logging with centralized secret/PII redaction."""
    redaction_filter = SensitiveDataFilter(
        extra_secrets=extra_secrets,
        redact_pii=redact_pii,
    )
    handler = logging.StreamHandler()
    handler.setFormatter(StructuredJsonFormatter())
    handler.addFilter(redaction_filter)

    root_logger = logging.getLogger()
    root_logger.handlers.clear()
    root_logger.setLevel(level.upper())
    root_logger.addHandler(handler)
    root_logger.addFilter(redaction_filter)

    return redaction_filter
