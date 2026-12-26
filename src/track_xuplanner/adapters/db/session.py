"""Async database engine and session lifecycle management."""

from __future__ import annotations

from pathlib import Path

from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)

from track_xuplanner.adapters.db.orm_models import Base


def normalize_async_database_url(database_url: str) -> str:
    """Normalize sync-style DB URLs to async drivers and ensure local SQLite directories exist."""
    url = database_url.strip()
    if url.startswith("sqlite:///"):
        async_url = "sqlite+aiosqlite:///" + url[len("sqlite:///") :]
    elif url.startswith("postgresql://"):
        async_url = "postgresql+asyncpg://" + url[len("postgresql://") :]
    elif url.startswith("postgres://"):
        async_url = "postgresql+asyncpg://" + url[len("postgres://") :]
    else:
        async_url = url

    sqlite_prefix = "sqlite+aiosqlite:///"
    if async_url.startswith(sqlite_prefix):
        raw_path = async_url[len(sqlite_prefix) :].split("?", maxsplit=1)[0]
        if raw_path and raw_path != ":memory:" and not raw_path.startswith("file::memory:"):
            db_file = Path(raw_path)
            db_file.parent.mkdir(parents=True, exist_ok=True)

    return async_url


class DatabaseManager:
    """Owns the async SQLAlchemy engine and session factory for an application instance."""

    def __init__(self, database_url: str) -> None:
        self.database_url = normalize_async_database_url(database_url)
        self.engine: AsyncEngine = create_async_engine(
            self.database_url,
            future=True,
            pool_pre_ping=True,
        )
        self.session_factory: async_sessionmaker[AsyncSession] = async_sessionmaker(
            bind=self.engine,
            expire_on_commit=False,
            autoflush=False,
        )

    async def init_schema(self) -> None:
        """Create missing database tables idempotently."""
        async with self.engine.begin() as conn:
            await conn.run_sync(Base.metadata.create_all)

    def create_session(self) -> AsyncSession:
        """Instantiate a new async database session."""
        return self.session_factory()

    async def dispose(self) -> None:
        """Close pooled connections cleanly on application shutdown."""
        await self.engine.dispose()
