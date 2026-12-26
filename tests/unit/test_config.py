"""Unit tests for application settings and secret loading (`core/config.py`)."""

from __future__ import annotations

import pytest
from pydantic import SecretStr, ValidationError

from tests.conftest import make_settings
from track_xuplanner.core.config import get_settings


def test_default_settings_enforce_privacy_and_safe_defaults(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("OPENROUTESERVICE_API_KEY", raising=False)

    settings = make_settings()

    assert settings.app_env == "development"
    assert settings.gemini_api_key is None
    assert settings.gemini_agent_model == "gemini-4-hydrogen"
    assert settings.gemini_light_model == "gemini-3.5-flash-lite"
    assert settings.gemini_embedding_model == "gemini-embedding-001"
    assert settings.gemini_store_interactions is False
    assert settings.enable_pii_redaction is True
    assert settings.allow_byok_header is True
    assert settings.collect_known_secrets() == ()


def test_empty_string_secrets_normalize_to_none() -> None:
    settings = make_settings(
        gemini_api_key="   ",
        openrouteservice_api_key=SecretStr("  "),
    )

    assert settings.gemini_api_key is None
    assert settings.openrouteservice_api_key is None
    assert settings.collect_known_secrets() == ()


def test_allowed_origins_parses_csv_json_and_list() -> None:
    csv_settings = make_settings(
        allowed_origins="http://localhost:3000, http://localhost:5173 ",
    )
    assert csv_settings.allowed_origins == [
        "http://localhost:3000",
        "http://localhost:5173",
    ]

    json_settings = make_settings(
        allowed_origins='["https://app.example.com"]',
    )
    assert json_settings.allowed_origins == ["https://app.example.com"]

    empty_settings = make_settings(allowed_origins="   ")
    assert empty_settings.allowed_origins == []

    list_settings = make_settings(allowed_origins=["http://localhost:8000"])
    assert list_settings.allowed_origins == ["http://localhost:8000"]


def test_invalid_allowed_origins_raises_validation_error() -> None:
    with pytest.raises(ValidationError):
        make_settings(allowed_origins=12345)


def test_collect_known_secrets_and_cached_getter(monkeypatch: pytest.MonkeyPatch) -> None:
    fake_key = "SyntheticUnitKey_Alpha1234567890"  # pragma: allowlist secret
    settings = make_settings(gemini_api_key=SecretStr(fake_key))

    assert isinstance(settings.gemini_api_key, SecretStr)
    assert settings.collect_known_secrets() == (fake_key,)

    get_settings.cache_clear()
    monkeypatch.setenv("APP_ENV", "test")
    cached = get_settings()
    assert cached.app_env == "test"
    get_settings.cache_clear()
