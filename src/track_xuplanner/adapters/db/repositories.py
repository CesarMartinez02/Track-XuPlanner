"""SQLAlchemy implementations of Location, Preference, Plan, and Document repositories."""

from __future__ import annotations

import uuid
from datetime import UTC, datetime
from typing import Any, Literal, cast

from pydantic import ValidationError
from sqlalchemy import func, or_, select
from sqlalchemy.ext.asyncio import AsyncSession

from track_xuplanner.adapters.db.orm_models import (
    MobilityPreferenceORM,
    PlanActionProposalORM,
    PlanORM,
    SavedLocationORM,
    VaultDocumentORM,
)
from track_xuplanner.domain.models import (
    DocumentType,
    ExtractedTicketMetadata,
    IndexingMode,
    MobilityPreference,
    Plan,
    PlanActionProposal,
    PlanCategory,
    PlanPriority,
    PlanStatus,
    ProposalActionKind,
    ProposalStatus,
    ProposedPlanChanges,
    SavedLocation,
    TransportMode,
    VaultDocument,
    clean_alias_display,
    ensure_utc,
    normalize_alias_key,
)
from track_xuplanner.domain.ports import (
    DomainValidationError,
    EntityConflictError,
    EntityNotFoundError,
)

_SINGLETON_PREF_ID = 1


def _location_to_domain(row: SavedLocationORM) -> SavedLocation:
    return SavedLocation(
        id=row.id,
        alias=row.alias,
        latitude=row.latitude,
        longitude=row.longitude,
        address_private=row.address_private,
        created_at=ensure_utc(row.created_at),
        updated_at=ensure_utc(row.updated_at),
    )


def _plan_to_domain(row: PlanORM) -> Plan:
    return Plan(
        id=row.id,
        title=row.title,
        category=cast(PlanCategory, row.category),
        start_at=ensure_utc(row.start_at),
        end_at=ensure_utc(row.end_at),
        origin_alias=row.origin_alias,
        destination_alias=row.destination_alias,
        transport_mode=cast(TransportMode | None, row.transport_mode),
        priority=cast(PlanPriority, row.priority),
        status=cast(PlanStatus, row.status),
        notes=row.notes,
        created_at=ensure_utc(row.created_at),
        updated_at=ensure_utc(row.updated_at),
    )


class SQLAlchemyLocationRepository:
    """Async repository for alias-identified saved places (`RF-02`)."""

    def __init__(self, session: AsyncSession) -> None:
        self._session = session

    async def create(
        self,
        *,
        alias: str,
        latitude: float,
        longitude: float,
        address_private: str | None = None,
    ) -> SavedLocation:
        try:
            display_alias = clean_alias_display(alias)
            alias_key = normalize_alias_key(display_alias)
        except ValueError as exc:
            raise DomainValidationError(str(exc)) from None

        existing = await self._get_row_by_key(alias_key)
        if existing is not None:
            raise EntityConflictError(f"Location alias '{display_alias}' is already registered.")

        now = datetime.now(UTC)
        try:
            validated = SavedLocation(
                id=str(uuid.uuid4()),
                alias=display_alias,
                latitude=latitude,
                longitude=longitude,
                address_private=address_private.strip() if address_private else None,
                created_at=now,
                updated_at=now,
            )
        except ValidationError as exc:
            raise DomainValidationError("Invalid saved location parameters.") from exc

        row = SavedLocationORM(
            id=validated.id,
            alias=validated.alias,
            alias_key=alias_key,
            latitude=validated.latitude,
            longitude=validated.longitude,
            address_private=validated.address_private,
            created_at=validated.created_at,
            updated_at=validated.updated_at,
        )
        self._session.add(row)
        await self._session.commit()
        return validated

    async def list_all(self) -> list[SavedLocation]:
        stmt = select(SavedLocationORM).order_by(SavedLocationORM.alias_key.asc())
        rows = (await self._session.execute(stmt)).scalars().all()
        return [_location_to_domain(row) for row in rows]

    async def get_by_alias(self, alias: str) -> SavedLocation | None:
        try:
            alias_key = normalize_alias_key(alias)
        except ValueError:
            return None
        row = await self._get_row_by_key(alias_key)
        return _location_to_domain(row) if row is not None else None

    async def update_by_alias(
        self,
        alias: str,
        *,
        new_alias: str | None = None,
        latitude: float | None = None,
        longitude: float | None = None,
        address_private: str | None = None,
        update_address: bool = False,
    ) -> SavedLocation:
        try:
            current_key = normalize_alias_key(alias)
        except ValueError as exc:
            raise DomainValidationError(str(exc)) from None

        row = await self._get_row_by_key(current_key)
        if row is None:
            raise EntityNotFoundError(f"Saved location '{alias}' was not found.")

        old_display_alias = row.alias
        target_alias = old_display_alias
        target_key = current_key

        if new_alias is not None:
            try:
                target_alias = clean_alias_display(new_alias)
                target_key = normalize_alias_key(target_alias)
            except ValueError as exc:
                raise DomainValidationError(str(exc)) from None

            if target_key != current_key:
                collision = await self._get_row_by_key(target_key)
                if collision is not None:
                    raise EntityConflictError(
                        f"Location alias '{target_alias}' is already registered."
                    )

        next_lat = latitude if latitude is not None else row.latitude
        next_lon = longitude if longitude is not None else row.longitude
        next_addr = (
            address_private.strip()
            if (update_address and address_private)
            else (None if update_address else row.address_private)
        )
        now = datetime.now(UTC)

        try:
            validated = SavedLocation(
                id=row.id,
                alias=target_alias,
                latitude=next_lat,
                longitude=next_lon,
                address_private=next_addr,
                created_at=ensure_utc(row.created_at),
                updated_at=now,
            )
        except ValidationError as exc:
            raise DomainValidationError("Invalid saved location update parameters.") from exc

        row.alias = validated.alias
        row.alias_key = target_key
        row.latitude = validated.latitude
        row.longitude = validated.longitude
        row.address_private = validated.address_private
        row.updated_at = validated.updated_at

        if target_alias != old_display_alias:
            await self._cascade_alias_rename(current_key, target_alias)

        await self._session.commit()
        return validated

    async def delete_by_alias(self, alias: str) -> None:
        try:
            alias_key = normalize_alias_key(alias)
        except ValueError as exc:
            raise DomainValidationError(str(exc)) from None

        row = await self._get_row_by_key(alias_key)
        if row is None:
            raise EntityNotFoundError(f"Saved location '{alias}' was not found.")

        active_plans_stmt = select(PlanORM.id).where(
            PlanORM.status == "scheduled",
            or_(
                func.lower(PlanORM.destination_alias) == alias_key,
                func.lower(PlanORM.origin_alias) == alias_key,
            ),
        )
        in_use = (await self._session.execute(active_plans_stmt)).scalar_one_or_none()
        if in_use is not None:
            raise EntityConflictError(
                f"Cannot delete location '{row.alias}' because it is referenced "
                "by active scheduled plans."
            )

        await self._session.delete(row)
        await self._session.commit()

    async def _get_row_by_key(self, alias_key: str) -> SavedLocationORM | None:
        stmt = select(SavedLocationORM).where(SavedLocationORM.alias_key == alias_key)
        return (await self._session.execute(stmt)).scalar_one_or_none()

    async def _cascade_alias_rename(self, old_key: str, new_display_alias: str) -> None:
        stmt = select(PlanORM).where(
            or_(
                func.lower(PlanORM.destination_alias) == old_key,
                func.lower(PlanORM.origin_alias) == old_key,
            )
        )
        affected_plans = (await self._session.execute(stmt)).scalars().all()
        for plan_row in affected_plans:
            if plan_row.origin_alias and normalize_alias_key(plan_row.origin_alias) == old_key:
                plan_row.origin_alias = new_display_alias
            if normalize_alias_key(plan_row.destination_alias) == old_key:
                plan_row.destination_alias = new_display_alias


class SQLAlchemyPreferenceRepository:
    """Async repository for personal mobility preferences (`RF-03`)."""

    def __init__(self, session: AsyncSession) -> None:
        self._session = session

    async def get(self) -> MobilityPreference:
        stmt = select(MobilityPreferenceORM).where(MobilityPreferenceORM.id == _SINGLETON_PREF_ID)
        row = (await self._session.execute(stmt)).scalar_one_or_none()
        if row is None:
            return MobilityPreference()
        return MobilityPreference(
            preferred_mode=cast(TransportMode, row.preferred_mode),
            arrival_buffer_minutes=row.arrival_buffer_minutes,
            max_rain_walk_minutes=row.max_rain_walk_minutes,
            rain_probability_threshold=row.rain_probability_threshold,
            avoid_tolls=row.avoid_tolls,
            accessibility_notes=row.accessibility_notes,
            updated_at=ensure_utc(row.updated_at),
        )

    async def save(
        self,
        *,
        preferred_mode: TransportMode,
        arrival_buffer_minutes: int,
        max_rain_walk_minutes: int,
        rain_probability_threshold: int,
        avoid_tolls: bool,
        accessibility_notes: str | None = None,
    ) -> MobilityPreference:
        now = datetime.now(UTC)
        cleaned_notes = accessibility_notes.strip() if accessibility_notes else None
        try:
            validated = MobilityPreference(
                preferred_mode=preferred_mode,
                arrival_buffer_minutes=arrival_buffer_minutes,
                max_rain_walk_minutes=max_rain_walk_minutes,
                rain_probability_threshold=rain_probability_threshold,
                avoid_tolls=avoid_tolls,
                accessibility_notes=cleaned_notes,
                updated_at=now,
            )
        except ValidationError as exc:
            raise DomainValidationError("Invalid mobility preference values.") from exc

        stmt = select(MobilityPreferenceORM).where(MobilityPreferenceORM.id == _SINGLETON_PREF_ID)
        row = (await self._session.execute(stmt)).scalar_one_or_none()
        if row is None:
            row = MobilityPreferenceORM(
                id=_SINGLETON_PREF_ID,
                preferred_mode=validated.preferred_mode,
                arrival_buffer_minutes=validated.arrival_buffer_minutes,
                max_rain_walk_minutes=validated.max_rain_walk_minutes,
                rain_probability_threshold=validated.rain_probability_threshold,
                avoid_tolls=validated.avoid_tolls,
                accessibility_notes=validated.accessibility_notes,
                updated_at=validated.updated_at,
            )
            self._session.add(row)
        else:
            row.preferred_mode = validated.preferred_mode
            row.arrival_buffer_minutes = validated.arrival_buffer_minutes
            row.max_rain_walk_minutes = validated.max_rain_walk_minutes
            row.rain_probability_threshold = validated.rain_probability_threshold
            row.avoid_tolls = validated.avoid_tolls
            row.accessibility_notes = validated.accessibility_notes
            row.updated_at = validated.updated_at

        await self._session.commit()
        return validated


class SQLAlchemyPlanRepository:
    """Async repository for agenda plans and events (`RF-01`)."""

    def __init__(self, session: AsyncSession) -> None:
        self._session = session

    async def create(
        self,
        *,
        title: str,
        category: PlanCategory,
        start_at: datetime,
        end_at: datetime,
        destination_alias: str,
        origin_alias: str | None = None,
        transport_mode: TransportMode | None = None,
        priority: PlanPriority = "medium",
        status: PlanStatus = "scheduled",
        notes: str | None = None,
    ) -> Plan:
        now = datetime.now(UTC)
        try:
            validated = Plan(
                id=str(uuid.uuid4()),
                title=title,
                category=category,
                start_at=start_at,
                end_at=end_at,
                origin_alias=origin_alias,
                destination_alias=destination_alias,
                transport_mode=transport_mode,
                priority=priority,
                status=status,
                notes=notes.strip() if notes else None,
                created_at=now,
                updated_at=now,
            )
        except (ValidationError, ValueError) as exc:
            raise DomainValidationError(str(exc)) from exc

        row = PlanORM(
            id=validated.id,
            title=validated.title,
            category=validated.category,
            start_at=validated.start_at,
            end_at=validated.end_at,
            origin_alias=validated.origin_alias,
            destination_alias=validated.destination_alias,
            transport_mode=validated.transport_mode,
            priority=validated.priority,
            status=validated.status,
            notes=validated.notes,
            created_at=validated.created_at,
            updated_at=validated.updated_at,
        )
        self._session.add(row)
        await self._session.commit()
        return validated

    async def get_by_id(self, plan_id: str) -> Plan | None:
        stmt = select(PlanORM).where(PlanORM.id == plan_id)
        row = (await self._session.execute(stmt)).scalar_one_or_none()
        return _plan_to_domain(row) if row is not None else None

    async def list_plans(
        self,
        *,
        start_from: datetime | None = None,
        end_until: datetime | None = None,
        status: PlanStatus | None = None,
        category: PlanCategory | None = None,
    ) -> list[Plan]:
        stmt = select(PlanORM)
        if start_from is not None:
            stmt = stmt.where(PlanORM.end_at >= ensure_utc(start_from))
        if end_until is not None:
            stmt = stmt.where(PlanORM.start_at <= ensure_utc(end_until))
        if status is not None:
            stmt = stmt.where(PlanORM.status == status)
        if category is not None:
            stmt = stmt.where(PlanORM.category == category)

        stmt = stmt.order_by(PlanORM.start_at.asc())
        rows = (await self._session.execute(stmt)).scalars().all()
        return [_plan_to_domain(row) for row in rows]

    async def update(
        self,
        plan_id: str,
        *,
        updates: dict[str, Any],
    ) -> Plan:
        stmt = select(PlanORM).where(PlanORM.id == plan_id)
        row = (await self._session.execute(stmt)).scalar_one_or_none()
        if row is None:
            raise EntityNotFoundError(f"Plan '{plan_id}' was not found.")

        current = _plan_to_domain(row)
        merged = current.model_dump()
        merged.update(updates)
        merged["updated_at"] = datetime.now(UTC)
        if isinstance(merged.get("notes"), str):
            merged["notes"] = merged["notes"].strip() or None

        try:
            validated = Plan(**merged)
        except (ValidationError, ValueError) as exc:
            raise DomainValidationError(str(exc)) from exc

        row.title = validated.title
        row.category = validated.category
        row.start_at = validated.start_at
        row.end_at = validated.end_at
        row.origin_alias = validated.origin_alias
        row.destination_alias = validated.destination_alias
        row.transport_mode = validated.transport_mode
        row.priority = validated.priority
        row.status = validated.status
        row.notes = validated.notes
        row.updated_at = validated.updated_at

        await self._session.commit()
        return validated

    async def delete(self, plan_id: str) -> None:
        stmt = select(PlanORM).where(PlanORM.id == plan_id)
        row = (await self._session.execute(stmt)).scalar_one_or_none()
        if row is None:
            raise EntityNotFoundError(f"Plan '{plan_id}' was not found.")

        await self._session.delete(row)
        await self._session.commit()


def _document_to_domain(row: VaultDocumentORM) -> VaultDocument:
    parsed_meta = ExtractedTicketMetadata.model_validate_json(row.metadata_json)
    return VaultDocument(
        id=row.id,
        filename=row.filename,
        document_type=cast(DocumentType, row.document_type),
        content_type=row.content_type,
        size_bytes=row.size_bytes,
        sha256_hash=row.sha256_hash,
        chunk_count=row.chunk_count,
        indexing_mode=cast(IndexingMode, row.indexing_mode),
        injection_detected=row.injection_detected,
        metadata=parsed_meta,
        created_at=ensure_utc(row.created_at),
    )


class SQLAlchemyDocumentRepository:
    """Async repository for ingested user tickets, reservations, and policies (`RF-04`, `RF-05`)."""

    def __init__(self, session: AsyncSession) -> None:
        self._session = session

    async def save_document(
        self,
        document: VaultDocument,
        *,
        storage_filename: str,
    ) -> VaultDocument:
        row = VaultDocumentORM(
            id=document.id,
            filename=document.filename,
            storage_filename=storage_filename,
            document_type=document.document_type,
            content_type=document.content_type,
            size_bytes=document.size_bytes,
            sha256_hash=document.sha256_hash,
            chunk_count=document.chunk_count,
            indexing_mode=document.indexing_mode,
            injection_detected=document.injection_detected,
            metadata_json=document.metadata.model_dump_json(),
            created_at=document.created_at,
        )
        self._session.add(row)
        await self._session.commit()
        return document

    async def list_documents(self) -> list[VaultDocument]:
        stmt = select(VaultDocumentORM).order_by(VaultDocumentORM.created_at.desc())
        rows = (await self._session.execute(stmt)).scalars().all()
        return [_document_to_domain(row) for row in rows]

    async def get_document(self, document_id: str) -> VaultDocument | None:
        stmt = select(VaultDocumentORM).where(VaultDocumentORM.id == document_id)
        row = (await self._session.execute(stmt)).scalar_one_or_none()
        return _document_to_domain(row) if row is not None else None

    async def update_indexing_mode(
        self,
        document_id: str,
        *,
        indexing_mode: IndexingMode,
    ) -> None:
        stmt = select(VaultDocumentORM).where(VaultDocumentORM.id == document_id)
        row = (await self._session.execute(stmt)).scalar_one_or_none()
        if row is not None:
            row.indexing_mode = indexing_mode
            await self._session.commit()

    async def delete_document(self, document_id: str) -> str:
        stmt = select(VaultDocumentORM).where(VaultDocumentORM.id == document_id)
        row = (await self._session.execute(stmt)).scalar_one_or_none()
        if row is None:
            raise EntityNotFoundError(f"Document '{document_id}' was not found.")

        storage_filename = row.storage_filename
        await self._session.delete(row)
        await self._session.commit()
        return storage_filename


def _proposal_to_domain(row: PlanActionProposalORM) -> PlanActionProposal:
    changes = ProposedPlanChanges.model_validate_json(row.changes_json)
    return PlanActionProposal(
        id=row.id,
        plan_id=row.plan_id,
        action_kind=cast(ProposalActionKind, row.action_kind),
        summary=row.summary,
        changes=changes,
        status=cast(ProposalStatus, row.status),
        created_at=ensure_utc(row.created_at),
        resolved_at=ensure_utc(row.resolved_at) if row.resolved_at is not None else None,
    )


class SQLAlchemyActionProposalRepository:
    """Async repository for Human-in-the-Loop plan modification proposals (`RF-11`)."""

    def __init__(self, session: AsyncSession) -> None:
        self._session = session

    async def create(self, proposal: PlanActionProposal) -> PlanActionProposal:
        row = PlanActionProposalORM(
            id=proposal.id,
            plan_id=proposal.plan_id,
            action_kind=proposal.action_kind,
            summary=proposal.summary,
            changes_json=proposal.changes.model_dump_json(),
            status=proposal.status,
            created_at=proposal.created_at,
            resolved_at=proposal.resolved_at,
        )
        self._session.add(row)
        await self._session.commit()
        return proposal

    async def get_by_id(self, proposal_id: str) -> PlanActionProposal | None:
        stmt = select(PlanActionProposalORM).where(PlanActionProposalORM.id == proposal_id)
        row = (await self._session.execute(stmt)).scalar_one_or_none()
        return _proposal_to_domain(row) if row is not None else None

    async def list_proposals(
        self,
        *,
        status: ProposalStatus | None = None,
    ) -> list[PlanActionProposal]:
        stmt = select(PlanActionProposalORM)
        if status is not None:
            stmt = stmt.where(PlanActionProposalORM.status == status)
        stmt = stmt.order_by(PlanActionProposalORM.created_at.desc())
        rows = (await self._session.execute(stmt)).scalars().all()
        return [_proposal_to_domain(row) for row in rows]

    async def resolve(
        self,
        proposal_id: str,
        *,
        status: Literal["confirmed", "rejected"],
    ) -> PlanActionProposal:
        stmt = select(PlanActionProposalORM).where(PlanActionProposalORM.id == proposal_id)
        row = (await self._session.execute(stmt)).scalar_one_or_none()
        if row is None:
            raise EntityNotFoundError(f"Action proposal '{proposal_id}' was not found.")
        if row.status != "pending":
            raise EntityConflictError(
                f"Action proposal '{proposal_id}' was already resolved with status '{row.status}'."
            )

        row.status = status
        row.resolved_at = datetime.now(UTC)
        await self._session.commit()
        return _proposal_to_domain(row)
