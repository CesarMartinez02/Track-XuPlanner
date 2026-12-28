"""SQLAlchemy 2.0 ORM table mappings for locations, preferences, and agenda plans."""

from __future__ import annotations

from datetime import datetime

from sqlalchemy import Boolean, DateTime, Float, Integer, String, Text
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column


class Base(DeclarativeBase):
    """Declarative base class for Track-XuPlanner persistence tables."""


class SavedLocationORM(Base):
    """Persistence table for frequent user locations referenced by alias (`RF-02`)."""

    __tablename__ = "saved_locations"

    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    alias: Mapped[str] = mapped_column(String(64), nullable=False)
    alias_key: Mapped[str] = mapped_column(String(64), unique=True, index=True, nullable=False)
    latitude: Mapped[float] = mapped_column(Float, nullable=False)
    longitude: Mapped[float] = mapped_column(Float, nullable=False)
    address_private: Mapped[str | None] = mapped_column(String(300), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)


class MobilityPreferenceORM(Base):
    """Singleton persistence row for user mobility preferences (`RF-03`)."""

    __tablename__ = "mobility_preferences"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    preferred_mode: Mapped[str] = mapped_column(String(16), nullable=False)
    arrival_buffer_minutes: Mapped[int] = mapped_column(Integer, nullable=False)
    max_rain_walk_minutes: Mapped[int] = mapped_column(Integer, nullable=False)
    rain_probability_threshold: Mapped[int] = mapped_column(Integer, nullable=False)
    avoid_tolls: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    accessibility_notes: Mapped[str | None] = mapped_column(String(250), nullable=True)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)


class PlanORM(Base):
    """Persistence table for scheduled plans, commutes, and trip segments (`RF-01`)."""

    __tablename__ = "plans"

    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    title: Mapped[str] = mapped_column(String(160), nullable=False)
    category: Mapped[str] = mapped_column(String(32), index=True, nullable=False)
    start_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), index=True, nullable=False)
    end_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    origin_alias: Mapped[str | None] = mapped_column(String(64), nullable=True)
    destination_alias: Mapped[str] = mapped_column(String(64), nullable=False)
    transport_mode: Mapped[str | None] = mapped_column(String(16), nullable=True)
    priority: Mapped[str] = mapped_column(String(16), nullable=False)
    status: Mapped[str] = mapped_column(String(16), index=True, nullable=False)
    notes: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)


class VaultDocumentORM(Base):
    """Persistence table for ingested reservation/ticket vault documents (`RF-04`, `RF-05`)."""

    __tablename__ = "vault_documents"

    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    filename: Mapped[str] = mapped_column(String(200), nullable=False)
    storage_filename: Mapped[str] = mapped_column(String(128), nullable=False)
    document_type: Mapped[str] = mapped_column(String(16), nullable=False)
    content_type: Mapped[str] = mapped_column(String(64), nullable=False)
    size_bytes: Mapped[int] = mapped_column(Integer, nullable=False)
    sha256_hash: Mapped[str] = mapped_column(String(64), index=True, nullable=False)
    chunk_count: Mapped[int] = mapped_column(Integer, nullable=False)
    indexing_mode: Mapped[str] = mapped_column(String(24), nullable=False)
    injection_detected: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    metadata_json: Mapped[str] = mapped_column(Text, nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), index=True, nullable=False
    )


class PlanActionProposalORM(Base):
    """Persistence table for Human-in-the-Loop plan modification proposals (`RF-11`)."""

    __tablename__ = "plan_action_proposals"

    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    plan_id: Mapped[str] = mapped_column(String(36), index=True, nullable=False)
    action_kind: Mapped[str] = mapped_column(String(32), nullable=False)
    summary: Mapped[str] = mapped_column(String(300), nullable=False)
    changes_json: Mapped[str] = mapped_column(Text, nullable=False)
    status: Mapped[str] = mapped_column(String(16), index=True, nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), index=True, nullable=False
    )
    resolved_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
