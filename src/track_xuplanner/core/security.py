"""Secure resolution and validation of Gemini API keys (env and ephemeral BYOK)."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Literal

from pydantic import SecretStr

from track_xuplanner.core.config import Settings

BYOK_HEADER_NAME = "X-Gemini-Api-Key"
ApiKeySource = Literal["byok", "env", "none"]

_MIN_KEY_LENGTH = 16
_MAX_KEY_LENGTH = 256
_VALID_KEY_PATTERN = re.compile(r"^[A-Za-z0-9\-_]+$")


class SecurityConfigurationError(Exception):
    """Base exception for sanitized credential or security policy errors."""


class MissingApiKeyError(SecurityConfigurationError):
    """Raised when an operation requires a Gemini API key and none was configured."""


class InvalidApiKeyError(SecurityConfigurationError):
    """Raised when a supplied API key violates structural or safety constraints."""


class ByokNotAllowedError(SecurityConfigurationError):
    """Raised when a client supplies a BYOK header while BYOK is disabled."""


@dataclass(frozen=True, slots=True)
class ResolvedApiKey:
    """Ephemeral holder for a request-scoped or environment-backed Gemini API key."""

    secret: SecretStr | None
    source: ApiKeySource

    @property
    def is_configured(self) -> bool:
        """Return True if a usable API key is available."""
        return self.secret is not None

    def require_secret_value(self) -> str:
        """Extract raw key value strictly at the SDK boundary; raise if unconfigured."""
        if self.secret is None:
            raise MissingApiKeyError(
                "No Gemini API key is configured. Set GEMINI_API_KEY in the environment "
                "or provide the X-Gemini-Api-Key header when BYOK is enabled."
            )
        return self.secret.get_secret_value()

    def __repr__(self) -> str:
        return f"ResolvedApiKey(source={self.source!r}, configured={self.is_configured})"

    def __str__(self) -> str:
        return self.__repr__()


def validate_api_key_format(raw_key: str) -> str:
    """Validate structural integrity of an API key without ever echoing its value in errors."""
    cleaned = raw_key.strip()
    if not cleaned:
        raise InvalidApiKeyError("Provided Gemini API key cannot be empty.")
    if any(ch in cleaned for ch in ("\r", "\n", "\x00")):
        raise InvalidApiKeyError("Provided Gemini API key contains forbidden control characters.")
    if not (_MIN_KEY_LENGTH <= len(cleaned) <= _MAX_KEY_LENGTH):
        raise InvalidApiKeyError("Provided Gemini API key length is outside allowed bounds.")
    if not _VALID_KEY_PATTERN.fullmatch(cleaned):
        raise InvalidApiKeyError("Provided Gemini API key contains invalid characters.")
    return cleaned


def resolve_gemini_api_key(
    settings: Settings,
    byok_header_value: str | None = None,
) -> ResolvedApiKey:
    """Resolve Gemini API key from per-request BYOK header (ephemeral) or environment settings."""
    if byok_header_value is not None and byok_header_value.strip():
        if not settings.allow_byok_header:
            raise ByokNotAllowedError(
                "Per-request BYOK authentication via X-Gemini-Api-Key is disabled."
            )
        validated = validate_api_key_format(byok_header_value)
        return ResolvedApiKey(secret=SecretStr(validated), source="byok")

    if settings.gemini_api_key is not None:
        validated_env = validate_api_key_format(settings.gemini_api_key.get_secret_value())
        return ResolvedApiKey(secret=SecretStr(validated_env), source="env")

    return ResolvedApiKey(secret=None, source="none")
