"""Application configuration powered by Pydantic Settings with strict secret handling."""

from __future__ import annotations

import json
from functools import lru_cache
from typing import Annotated, Any, Literal

from pydantic import Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict

AppEnvironment = Literal["development", "test", "staging", "production"]
LogLevel = Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"]


class Settings(BaseSettings):
    """Centralized, validated settings loaded from environment variables or local `.env`."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # --- Application ---
    app_env: AppEnvironment = "development"
    app_log_level: LogLevel = "INFO"
    allowed_origins: Annotated[list[str], NoDecode] = Field(
        default_factory=lambda: ["http://localhost:3000", "http://localhost:8000"]
    )

    # --- Google Gemini API ---
    gemini_api_key: SecretStr | None = None
    gemini_agent_model: str = "gemini-4-hydrogen"
    gemini_light_model: str = "gemini-3.5-flash-lite"
    gemini_embedding_model: str = "gemini-embedding-001"
    gemini_store_interactions: bool = False
    gemini_timeout_seconds: float = Field(default=30.0, gt=0.0, le=300.0)
    gemini_max_retries: int = Field(default=3, ge=0, le=6)

    # --- External Mobility APIs ---
    open_meteo_base_url: str = "https://api.open-meteo.com/v1"
    osrm_base_url: str = "https://router.project-osrm.org"
    openrouteservice_base_url: str = "https://api.openrouteservice.org"
    openrouteservice_api_key: SecretStr | None = None
    external_api_timeout_seconds: float = Field(default=10.0, gt=0.0, le=60.0)
    external_api_max_retries: int = Field(default=2, ge=0, le=5)
    weather_cache_ttl_seconds: int = Field(default=600, ge=0, le=3600)

    # --- Local Storage ---
    database_url: str = "sqlite:///./data/track_xuplanner.db"
    vector_store_dir: str = "./data/vector_store"
    upload_dir: str = "./data/uploads"
    max_upload_size_mb: int = Field(default=5, ge=1, le=25)

    # --- Security & Privacy ---
    enable_pii_redaction: bool = True
    allow_byok_header: bool = True
    rate_limit_per_minute: int = Field(default=30, ge=1)

    @field_validator("gemini_api_key", "openrouteservice_api_key", mode="before")
    @classmethod
    def _empty_secret_to_none(cls, value: Any) -> Any:
        if value is None:
            return None
        if isinstance(value, SecretStr):
            raw = value.get_secret_value().strip()
            return SecretStr(raw) if raw else None
        if isinstance(value, str):
            stripped = value.strip()
            return stripped if stripped else None
        return value

    @field_validator("allowed_origins", mode="before")
    @classmethod
    def _parse_allowed_origins(cls, value: Any) -> list[str]:
        if isinstance(value, list):
            return [str(item).strip() for item in value if str(item).strip()]
        if isinstance(value, str):
            stripped = value.strip()
            if not stripped:
                return []
            if stripped.startswith("["):
                parsed = json.loads(stripped)
                if isinstance(parsed, list):
                    return [str(item).strip() for item in parsed if str(item).strip()]
            return [origin.strip() for origin in stripped.split(",") if origin.strip()]
        raise ValueError("ALLOWED_ORIGINS must be a comma-separated string or list of origins.")

    def collect_known_secrets(self) -> tuple[str, ...]:
        """Return active non-empty secrets strictly for in-memory log redaction registration."""
        secrets: list[str] = []
        for candidate in (self.gemini_api_key, self.openrouteservice_api_key):
            if candidate is not None:
                raw = candidate.get_secret_value()
                if raw:
                    secrets.append(raw)
        return tuple(secrets)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached application settings instance."""
    return Settings()
