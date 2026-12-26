"""Security regression tests guaranteeing zero leakage of API keys or PII (`RSEC-01..05`)."""

from __future__ import annotations

import io
import logging

from httpx import ASGITransport, AsyncClient
from pydantic import SecretStr

from tests.conftest import make_settings
from track_xuplanner.ai.gemini_client import GeminiClient
from track_xuplanner.core.logging import (
    SensitiveDataFilter,
    StructuredJsonFormatter,
    redact_sensitive_text,
    sanitize_data,
)
from track_xuplanner.core.security import BYOK_HEADER_NAME, resolve_gemini_api_key
from track_xuplanner.domain.ports import LLMProviderError
from track_xuplanner.main import create_app

# Synthetic test tokens matching real Google/Bearer credential shapes
SYNTHETIC_GOOGLE_KEY = "AIzaSyTestOnly_DoNotUse_998877665544332211"  # pragma: allowlist secret
SYNTHETIC_CUSTOM_SECRET = "CustomVaultSecret_ZxCvBnM_987654321"  # pragma: allowlist secret
SYNTHETIC_BEARER = (
    "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.syntheticPayloadToken"  # pragma: allowlist secret
)
SYNTHETIC_EMAIL = "viajero.prueba@example.org"
SYNTHETIC_PHONE = "+34 612-345-678"


def test_repr_and_str_never_expose_secrets() -> None:
    settings = make_settings(
        gemini_api_key=SecretStr(SYNTHETIC_GOOGLE_KEY),
        openrouteservice_api_key=SecretStr(SYNTHETIC_CUSTOM_SECRET),
    )
    resolved = resolve_gemini_api_key(settings)
    client = GeminiClient(resolved)

    for representation in (
        repr(settings),
        str(settings),
        settings.model_dump_json(),
        repr(resolved),
        str(resolved),
        repr(client),
        str(client),
    ):
        assert SYNTHETIC_GOOGLE_KEY not in representation
        assert SYNTHETIC_CUSTOM_SECRET not in representation


def test_redact_sensitive_text_and_sanitize_data_mask_keys_headers_and_pii() -> None:
    raw_text = (
        "Failed calling https://generativelanguage.googleapis.com/v1/interactions"
        f"?key={SYNTHETIC_GOOGLE_KEY} "
        f"headers: X-Gemini-Api-Key: {SYNTHETIC_CUSTOM_SECRET}, "
        f"Authorization: Bearer {SYNTHETIC_BEARER} "
        f"user={SYNTHETIC_EMAIL} phone={SYNTHETIC_PHONE}"
    )

    cleaned = redact_sensitive_text(raw_text, extra_secrets=(SYNTHETIC_CUSTOM_SECRET,))

    assert SYNTHETIC_GOOGLE_KEY not in cleaned
    assert SYNTHETIC_CUSTOM_SECRET not in cleaned
    assert SYNTHETIC_BEARER not in cleaned
    assert SYNTHETIC_EMAIL not in cleaned
    assert SYNTHETIC_PHONE not in cleaned
    assert "[REDACTED_" in cleaned

    nested = {
        "x_gemini_api_key": SYNTHETIC_GOOGLE_KEY,
        "secret_obj": SecretStr(SYNTHETIC_CUSTOM_SECRET),
        "notes": [f"Correo: {SYNTHETIC_EMAIL}"],
        "coords": (f"key={SYNTHETIC_GOOGLE_KEY}", 42),
    }
    cleaned_dict = sanitize_data(nested, extra_secrets=(SYNTHETIC_CUSTOM_SECRET,))
    serialized = str(cleaned_dict)

    assert SYNTHETIC_GOOGLE_KEY not in serialized
    assert SYNTHETIC_CUSTOM_SECRET not in serialized
    assert SYNTHETIC_EMAIL not in serialized


def test_logging_filter_redacts_interpolated_args_and_exception_tracebacks() -> None:
    stream = io.StringIO()
    handler = logging.StreamHandler(stream)
    redactor = SensitiveDataFilter(redact_pii=True)
    redactor.register_secret(SYNTHETIC_CUSTOM_SECRET)
    handler.addFilter(redactor)
    handler.setFormatter(StructuredJsonFormatter())

    sec_logger = logging.getLogger("track_xuplanner.security_audit_test")
    sec_logger.handlers.clear()
    sec_logger.setLevel(logging.INFO)
    sec_logger.propagate = False
    sec_logger.addHandler(handler)

    sec_logger.info(
        "Request failed for %s using key %s and secret %s",
        SYNTHETIC_EMAIL,
        SYNTHETIC_GOOGLE_KEY,
        SYNTHETIC_CUSTOM_SECRET,
    )

    try:
        raise RuntimeError(
            f"Crash with X-Gemini-Api-Key={SYNTHETIC_GOOGLE_KEY} and {SYNTHETIC_CUSTOM_SECRET}"
        )
    except RuntimeError:
        sec_logger.exception("Caught exception during upstream call")

    emitted = stream.getvalue()
    assert SYNTHETIC_GOOGLE_KEY not in emitted
    assert SYNTHETIC_CUSTOM_SECRET not in emitted
    assert SYNTHETIC_EMAIL not in emitted
    assert "[REDACTED_API_KEY]" in emitted
    assert "[REDACTED_SECRET]" in emitted
    assert SYNTHETIC_CUSTOM_SECRET not in redactor.sanitize_text(SYNTHETIC_CUSTOM_SECRET)


async def test_http_responses_and_unhandled_exceptions_never_leak_keys() -> None:
    settings = make_settings(
        app_env="test",
        gemini_api_key=SecretStr(SYNTHETIC_CUSTOM_SECRET),
    )
    app = create_app(settings=settings)

    @app.get("/api/v1/_explode_500")
    async def _explode_500() -> dict[str, str]:
        raise RuntimeError(
            f"DB crash while holding {SYNTHETIC_GOOGLE_KEY} and {SYNTHETIC_CUSTOM_SECRET}"
        )

    @app.get("/api/v1/_explode_llm")
    async def _explode_llm() -> dict[str, str]:
        raise LLMProviderError(
            f"Upstream failed with key={SYNTHETIC_GOOGLE_KEY} / {SYNTHETIC_CUSTOM_SECRET}",
            status_code=502,
        )

    async with AsyncClient(
        transport=ASGITransport(app=app, raise_app_exceptions=False),
        base_url="http://testserver",
    ) as client:
        resp_cfg = await client.get(
            "/api/v1/health/config",
            headers={BYOK_HEADER_NAME: SYNTHETIC_GOOGLE_KEY},
        )
        assert resp_cfg.status_code == 200
        assert SYNTHETIC_GOOGLE_KEY not in resp_cfg.text
        assert SYNTHETIC_CUSTOM_SECRET not in resp_cfg.text

        resp_500 = await client.get("/api/v1/_explode_500")
        assert resp_500.status_code == 500
        assert SYNTHETIC_GOOGLE_KEY not in resp_500.text
        assert SYNTHETIC_CUSTOM_SECRET not in resp_500.text

        resp_502 = await client.get("/api/v1/_explode_llm")
        assert resp_502.status_code == 502
        assert SYNTHETIC_GOOGLE_KEY not in resp_502.text
        assert SYNTHETIC_CUSTOM_SECRET not in resp_502.text


async def test_external_tool_errors_never_leak_openrouteservice_secret() -> None:
    from track_xuplanner.domain.ports import RouteProviderError

    settings = make_settings(
        app_env="test",
        openrouteservice_api_key=SecretStr(SYNTHETIC_CUSTOM_SECRET),
    )
    app = create_app(settings=settings)

    @app.get("/api/v1/_explode_route")
    async def _explode_route() -> dict[str, str]:
        raise RouteProviderError(
            f"ORS failed with Authorization: {SYNTHETIC_CUSTOM_SECRET}",
            status_code=502,
        )

    async with AsyncClient(
        transport=ASGITransport(app=app, raise_app_exceptions=False),
        base_url="http://testserver",
    ) as client:
        resp = await client.get("/api/v1/_explode_route")
        assert resp.status_code == 502
        assert SYNTHETIC_CUSTOM_SECRET not in resp.text
        assert "[REDACTED_" in resp.text
