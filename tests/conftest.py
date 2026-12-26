"""Shared test utilities ensuring deterministic isolation from local `.env` files."""

from __future__ import annotations

from typing import Any

from track_xuplanner.core.config import Settings


def make_settings(**overrides: Any) -> Settings:
    """Instantiate `Settings` isolated from any developer `.env` file on disk."""
    params: dict[str, Any] = {"_env_file": None}
    params.update(overrides)
    return Settings(**params)
