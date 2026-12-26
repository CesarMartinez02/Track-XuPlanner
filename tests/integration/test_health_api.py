"""Integration tests for FastAPI health, configuration verification, and middleware hardening."""

from __future__ import annotations

from typing import Annotated

from fastapi import Depends, Query
from httpx import ASGITransport, AsyncClient
from pydantic import SecretStr

from tests.conftest import make_settings
from track_xuplanner.api.deps import get_llm_client
from track_xuplanner.core.security import BYOK_HEADER_NAME, MissingApiKeyError
from track_xuplanner.domain.ports import (
    LLMAuthenticationError,
    LLMClient,
    LLMRateLimitError,
    LLMTimeoutError,
)
from track_xuplanner.main import create_app

FAKE_ENV_KEY = "EnvIntegrationKey_1234567890_Safe"  # pragma: allowlist secret
FAKE_BYOK_KEY = "ByokIntegrationKey_0987654321_Safe"  # pragma: allowlist secret


async def test_health_endpoint_returns_liveness_and_security_headers() -> None:
    settings = make_settings(app_env="test", gemini_api_key=None)
    app = create_app(settings=settings)

    async with AsyncClient(
        transport=ASGITransport(app=app),
        base_url="http://testserver",
    ) as client:
        response = await client.get(
            "/api/v1/health",
            headers={"X-Trace-Id": "trace-phase1-check"},
        )

    assert response.status_code == 200
    assert response.headers["X-Trace-Id"] == "trace-phase1-check"
    assert response.headers["X-Content-Type-Options"] == "nosniff"
    assert response.headers["Cache-Control"] == "no-store"
    payload = response.json()
    assert payload["status"] == "ok"
    assert payload["service"] == "track-xuplanner"
    assert payload["environment"] == "test"


async def test_config_verification_reports_none_env_and_byok_modes() -> None:
    unconfigured_app = create_app(settings=make_settings(app_env="test", gemini_api_key=None))
    async with AsyncClient(
        transport=ASGITransport(app=unconfigured_app),
        base_url="http://testserver",
    ) as client:
        resp_none = await client.get("/api/v1/health/config")
        assert resp_none.status_code == 200
        assert resp_none.json()["gemini_configured"] is False
        assert resp_none.json()["key_source"] == "none"

        resp_byok = await client.get(
            "/api/v1/health/config",
            headers={BYOK_HEADER_NAME: FAKE_BYOK_KEY},
        )
        assert resp_byok.status_code == 200
        assert resp_byok.json()["gemini_configured"] is True
        assert resp_byok.json()["key_source"] == "byok"
        assert resp_byok.json()["store_interactions"] is False

    env_app = create_app(
        settings=make_settings(
            app_env="test",
            gemini_api_key=SecretStr(FAKE_ENV_KEY),
        )
    )
    async with AsyncClient(
        transport=ASGITransport(app=env_app),
        base_url="http://testserver",
    ) as client:
        resp_env = await client.get("/api/v1/health/config")
        assert resp_env.status_code == 200
        assert resp_env.json()["gemini_configured"] is True
        assert resp_env.json()["key_source"] == "env"


async def test_byok_forbidden_and_invalid_key_responses_are_clean() -> None:
    no_byok_app = create_app(settings=make_settings(app_env="test", allow_byok_header=False))
    async with AsyncClient(
        transport=ASGITransport(app=no_byok_app),
        base_url="http://testserver",
    ) as client:
        forbidden = await client.get(
            "/api/v1/health/config",
            headers={BYOK_HEADER_NAME: FAKE_BYOK_KEY},
        )
        assert forbidden.status_code == 403

    byok_app = create_app(settings=make_settings(app_env="test", allow_byok_header=True))
    async with AsyncClient(
        transport=ASGITransport(app=byok_app),
        base_url="http://testserver",
    ) as client:
        invalid = await client.get(
            "/api/v1/health/config",
            headers={BYOK_HEADER_NAME: "too-short"},
        )
        assert invalid.status_code == 422


async def test_llm_dependency_and_global_error_handlers() -> None:
    settings = make_settings(app_env="test", gemini_api_key=None)
    app = create_app(settings=settings)

    @app.get("/api/v1/_test_llm")
    async def _probe_llm(
        llm: Annotated[LLMClient, Depends(get_llm_client)],
    ) -> dict[str, str]:
        return {"client": repr(llm)}

    @app.get("/api/v1/_test_errors")
    async def _probe_errors(
        kind: Annotated[int, Query(ge=1, le=4)],
    ) -> dict[str, str]:
        if kind == 1:
            raise LLMRateLimitError("Upstream 429 quota exceeded", status_code=429, retryable=True)
        if kind == 2:
            raise LLMAuthenticationError("Bad key", status_code=401)
        if kind == 3:
            raise LLMTimeoutError("Deadline exceeded", status_code=504)
        raise MissingApiKeyError("Missing key")

    async with AsyncClient(
        transport=ASGITransport(app=app),
        base_url="http://testserver",
    ) as client:
        missing_resp = await client.get("/api/v1/_test_llm")
        assert missing_resp.status_code == 503

        ok_resp = await client.get(
            "/api/v1/_test_llm",
            headers={BYOK_HEADER_NAME: FAKE_BYOK_KEY},
        )
        assert ok_resp.status_code == 200
        assert FAKE_BYOK_KEY not in ok_resp.text

        assert (await client.get("/api/v1/_test_errors?kind=1")).status_code == 429
        assert (await client.get("/api/v1/_test_errors?kind=2")).status_code == 401
        assert (await client.get("/api/v1/_test_errors?kind=3")).status_code == 504
        assert (await client.get("/api/v1/_test_errors?kind=4")).status_code == 503
        validation_resp = await client.get("/api/v1/_test_errors?kind=999")
        assert validation_resp.status_code == 422
        assert "trace_id" in validation_resp.json()
