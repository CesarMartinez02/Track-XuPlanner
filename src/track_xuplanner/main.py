"""FastAPI application entrypoint with security hardening, lifespan, and sanitized errors."""

from __future__ import annotations

import logging
import re
import time
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from typing import Any

import httpx
from fastapi import FastAPI, Request, Response, status
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from track_xuplanner import __version__
from track_xuplanner.adapters.db.session import DatabaseManager
from track_xuplanner.api.deps import (
    build_route_provider,
    build_weather_provider,
    get_app_settings,
)
from track_xuplanner.api.v1.assistant import router as assistant_router
from track_xuplanner.api.v1.documents import router as documents_router
from track_xuplanner.api.v1.health import router as health_router
from track_xuplanner.api.v1.plans import router as domain_v1_router
from track_xuplanner.core.config import Settings, get_settings
from track_xuplanner.core.logging import (
    configure_logging,
    get_trace_id,
    redact_sensitive_text,
    reset_trace_id,
    set_trace_id,
)
from track_xuplanner.core.security import (
    BYOK_HEADER_NAME,
    ByokNotAllowedError,
    InvalidApiKeyError,
    MissingApiKeyError,
    SecurityConfigurationError,
)
from track_xuplanner.domain.ports import (
    DomainError,
    DomainValidationError,
    EntityConflictError,
    EntityNotFoundError,
    ExternalToolError,
    InvalidUploadError,
    LLMAuthenticationError,
    LLMProviderError,
    LLMRateLimitError,
    LLMTimeoutError,
    RateLimitExceededError,
    UnauthorizedToolError,
    UnsupportedMediaTypeError,
    UploadTooLargeError,
)

logger = logging.getLogger(__name__)
_SAFE_TRACE_ID_RE = re.compile(r"^[A-Za-z0-9\-_]{4,64}$")


def _extract_safe_trace_id(raw_header: str | None) -> str | None:
    if raw_header and _SAFE_TRACE_ID_RE.fullmatch(raw_header.strip()):
        return raw_header.strip()
    return None


def create_app(settings: Settings | None = None) -> FastAPI:
    """Construct and configure a hardened FastAPI application instance."""
    active_settings = settings or get_settings()
    known_secrets = active_settings.collect_known_secrets()

    configure_logging(
        level=active_settings.app_log_level,
        extra_secrets=known_secrets,
        redact_pii=active_settings.enable_pii_redaction,
    )

    @asynccontextmanager
    async def lifespan(app_instance: FastAPI) -> AsyncIterator[None]:
        db_manager = getattr(app_instance.state, "db_manager", None)
        if not isinstance(db_manager, DatabaseManager):
            db_manager = DatabaseManager(active_settings.database_url)
            app_instance.state.db_manager = db_manager
        await db_manager.init_schema()
        app_instance.state.db_schema_ready = True

        http_client = httpx.AsyncClient(timeout=active_settings.external_api_timeout_seconds)
        app_instance.state.http_client = http_client
        if getattr(app_instance.state, "weather_provider", None) is None:
            app_instance.state.weather_provider = build_weather_provider(
                active_settings,
                http_client=http_client,
            )
        if getattr(app_instance.state, "route_provider", None) is None:
            app_instance.state.route_provider = build_route_provider(
                active_settings,
                http_client=http_client,
            )
        try:
            yield
        finally:
            await http_client.aclose()
            await db_manager.dispose()

    is_prod = active_settings.app_env == "production"
    application = FastAPI(
        title="Track-XuPlanner API",
        version=__version__,
        description="Personal commute, agenda, and reservations copilot API.",
        docs_url=None if is_prod else "/docs",
        redoc_url=None if is_prod else "/redoc",
        openapi_url=None if is_prod else "/openapi.json",
        lifespan=lifespan,
    )

    if settings is not None:
        application.dependency_overrides[get_app_settings] = lambda: active_settings

    application.add_middleware(
        CORSMiddleware,
        allow_origins=active_settings.allowed_origins,
        allow_credentials=False,
        allow_methods=["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"],
        allow_headers=["Content-Type", "Accept", BYOK_HEADER_NAME, "X-Trace-Id"],
        expose_headers=["X-Trace-Id"],
    )

    @application.middleware("http")
    async def trace_and_security_headers_middleware(
        request: Request,
        call_next: Callable[[Request], Awaitable[Response]],
    ) -> Response:
        incoming_trace = _extract_safe_trace_id(request.headers.get("X-Trace-Id"))
        token = set_trace_id(incoming_trace)
        started = time.perf_counter()
        try:
            response = await call_next(request)
            elapsed_ms = round((time.perf_counter() - started) * 1000.0, 2)
            trace_id = get_trace_id()
            response.headers["X-Trace-Id"] = trace_id
            response.headers["X-Content-Type-Options"] = "nosniff"
            response.headers["X-Frame-Options"] = "DENY"
            if request.url.path.startswith("/api/"):
                response.headers["Cache-Control"] = "no-store"

            logger.info(
                "HTTP %s %s -> %d (%.2f ms)",
                request.method,
                request.url.path,
                response.status_code,
                elapsed_ms,
            )
            return response
        finally:
            reset_trace_id(token)

    @application.exception_handler(RequestValidationError)
    async def handle_validation_error(
        _request: Request,
        exc: RequestValidationError,
    ) -> JSONResponse:
        sanitized_errors: list[dict[str, Any]] = []
        for err in exc.errors():
            sanitized_errors.append(
                {
                    "loc": list(err.get("loc", ())),
                    "msg": redact_sensitive_text(
                        str(err.get("msg", "Invalid input")),
                        extra_secrets=known_secrets,
                    ),
                    "type": str(err.get("type", "validation_error")),
                }
            )
        return JSONResponse(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            content={"detail": sanitized_errors, "trace_id": get_trace_id()},
        )

    @application.exception_handler(DomainError)
    async def handle_domain_error(
        _request: Request,
        exc: DomainError,
    ) -> JSONResponse:
        if isinstance(exc, EntityNotFoundError):
            code = status.HTTP_404_NOT_FOUND
        elif isinstance(exc, EntityConflictError):
            code = status.HTTP_409_CONFLICT
        elif isinstance(exc, UnauthorizedToolError):
            code = status.HTTP_403_FORBIDDEN
        elif isinstance(exc, RateLimitExceededError):
            code = status.HTTP_429_TOO_MANY_REQUESTS
        elif isinstance(exc, UploadTooLargeError):
            code = 413
        elif isinstance(exc, UnsupportedMediaTypeError):
            code = status.HTTP_415_UNSUPPORTED_MEDIA_TYPE
        elif isinstance(exc, (DomainValidationError, InvalidUploadError)):
            code = status.HTTP_422_UNPROCESSABLE_CONTENT
        else:
            code = status.HTTP_400_BAD_REQUEST

        safe_msg = redact_sensitive_text(str(exc), extra_secrets=known_secrets)
        return JSONResponse(
            status_code=code,
            content={"detail": safe_msg, "trace_id": get_trace_id()},
        )

    @application.exception_handler(ExternalToolError)
    async def handle_external_tool_error(
        _request: Request,
        exc: ExternalToolError,
    ) -> JSONResponse:
        if exc.status_code == 504:
            code = status.HTTP_504_GATEWAY_TIMEOUT
        elif exc.status_code == 429:
            code = status.HTTP_429_TOO_MANY_REQUESTS
        else:
            code = status.HTTP_502_BAD_GATEWAY

        safe_msg = redact_sensitive_text(str(exc), extra_secrets=known_secrets)
        return JSONResponse(
            status_code=code,
            content={"detail": safe_msg, "trace_id": get_trace_id()},
        )

    @application.exception_handler(SecurityConfigurationError)
    async def handle_security_error(
        _request: Request,
        exc: SecurityConfigurationError,
    ) -> JSONResponse:
        if isinstance(exc, ByokNotAllowedError):
            code = status.HTTP_403_FORBIDDEN
        elif isinstance(exc, InvalidApiKeyError):
            code = status.HTTP_422_UNPROCESSABLE_CONTENT
        elif isinstance(exc, MissingApiKeyError):
            code = status.HTTP_503_SERVICE_UNAVAILABLE
        else:
            code = status.HTTP_400_BAD_REQUEST

        safe_msg = redact_sensitive_text(str(exc), extra_secrets=known_secrets)
        return JSONResponse(
            status_code=code,
            content={"detail": safe_msg, "trace_id": get_trace_id()},
        )

    @application.exception_handler(LLMProviderError)
    async def handle_llm_provider_error(
        _request: Request,
        exc: LLMProviderError,
    ) -> JSONResponse:
        if isinstance(exc, LLMAuthenticationError):
            code = status.HTTP_401_UNAUTHORIZED
        elif isinstance(exc, LLMRateLimitError):
            code = status.HTTP_429_TOO_MANY_REQUESTS
        elif isinstance(exc, LLMTimeoutError):
            code = status.HTTP_504_GATEWAY_TIMEOUT
        else:
            code = status.HTTP_502_BAD_GATEWAY

        safe_msg = redact_sensitive_text(str(exc), extra_secrets=known_secrets)
        return JSONResponse(
            status_code=code,
            content={"detail": safe_msg, "trace_id": get_trace_id()},
        )

    @application.exception_handler(Exception)
    async def handle_unexpected_error(
        _request: Request,
        _exc: Exception,
    ) -> JSONResponse:
        logger.exception("Unhandled application error")
        return JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content={"detail": "Internal server error.", "trace_id": get_trace_id()},
        )

    application.include_router(health_router, prefix="/api/v1")
    application.include_router(domain_v1_router, prefix="/api/v1")
    application.include_router(documents_router, prefix="/api/v1")
    application.include_router(assistant_router, prefix="/api/v1")
    return application


app = create_app()
