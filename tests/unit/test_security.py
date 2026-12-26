"""Unit tests for credential resolution and BYOK security policies (`core/security.py`)."""

from __future__ import annotations

import pytest
from pydantic import SecretStr

from tests.conftest import make_settings
from track_xuplanner.core.security import (
    ByokNotAllowedError,
    InvalidApiKeyError,
    MissingApiKeyError,
    resolve_gemini_api_key,
    validate_api_key_format,
)

FAKE_ENV_KEY = "EnvSyntheticKey_1234567890_Valid"  # pragma: allowlist secret
FAKE_BYOK_KEY = "ByokSyntheticKey_9876543210_Valid"  # pragma: allowlist secret


def test_resolve_returns_none_source_when_unconfigured() -> None:
    settings = make_settings(gemini_api_key=None)
    resolved = resolve_gemini_api_key(settings, byok_header_value=None)

    assert resolved.is_configured is False
    assert resolved.source == "none"
    with pytest.raises(MissingApiKeyError):
        resolved.require_secret_value()


def test_resolve_uses_environment_key_when_no_byok_header() -> None:
    settings = make_settings(gemini_api_key=SecretStr(FAKE_ENV_KEY))
    resolved = resolve_gemini_api_key(settings)

    assert resolved.is_configured is True
    assert resolved.source == "env"
    assert resolved.require_secret_value() == FAKE_ENV_KEY


def test_resolve_prefers_ephemeral_byok_over_environment_key() -> None:
    settings = make_settings(
        gemini_api_key=SecretStr(FAKE_ENV_KEY),
        allow_byok_header=True,
    )
    resolved = resolve_gemini_api_key(settings, byok_header_value=f"  {FAKE_BYOK_KEY}  ")

    assert resolved.is_configured is True
    assert resolved.source == "byok"
    assert resolved.require_secret_value() == FAKE_BYOK_KEY


def test_resolve_rejects_byok_when_disabled_in_settings() -> None:
    settings = make_settings(
        gemini_api_key=SecretStr(FAKE_ENV_KEY),
        allow_byok_header=False,
    )

    with pytest.raises(ByokNotAllowedError):
        resolve_gemini_api_key(settings, byok_header_value=FAKE_BYOK_KEY)


@pytest.mark.parametrize(
    "bad_key",
    [
        "",
        "   ",
        "short_key_123",
        "KeyWithInvalidSpaces Inside123456789",
        "KeyWithNewline\nInjection1234567890",
        "A" * 300,
    ],
)
def test_validate_api_key_format_rejects_malformed_inputs(bad_key: str) -> None:
    with pytest.raises(InvalidApiKeyError) as exc_info:
        validate_api_key_format(bad_key)

    if bad_key.strip():
        assert bad_key.strip() not in str(exc_info.value)
