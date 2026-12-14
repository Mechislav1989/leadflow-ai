"""Async repository for leads: idempotent save, dedup, recent listings."""

from __future__ import annotations

import asyncio
from typing import Any

from sqlalchemy import func, insert, select, update
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.dialects.sqlite import insert as sqlite_insert
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)
from sqlalchemy.sql.dml import Insert

from src.contracts import LeadSummary, Platform, VerificationStatus, VerifiedLead
from src.exceptions import StorageError
from src.logging_conf import get_logger
from src.storage.models import Base, LeadRow

logger = get_logger(__name__)


def build_engine(database_url: str) -> AsyncEngine:
    """Create the async engine for a database URL."""
    return create_async_engine(database_url, echo=False, pool_pre_ping=True)


async def init_db(engine: AsyncEngine) -> None:
    """Create tables if missing (demo convenience; prod uses migrations)."""
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)


def _insert_stmt(session: AsyncSession, values: dict[str, Any]) -> Insert:
    """Dialect-aware INSERT with ON CONFLICT DO NOTHING."""
    dialect = session.bind.dialect.name if session.bind is not None else ""
    if dialect == "postgresql":
        return pg_insert(LeadRow).values(**values).on_conflict_do_nothing(index_elements=["domain"])
    if dialect == "sqlite":
        return (
            sqlite_insert(LeadRow)
            .values(**values)
            .on_conflict_do_nothing(index_elements=["domain"])
        )
    return insert(LeadRow).values(**values)


class SqlLeadRepository:
    """LeadRepository implementation over SQLAlchemy async sessions."""

    def __init__(self, session_factory: async_sessionmaker[AsyncSession]) -> None:
        self._session_factory = session_factory
        self._lock = asyncio.Lock()

    async def save(self, lead: VerifiedLead) -> None:
        """Insert a lead; duplicate domains are silently skipped."""
        values: dict[str, Any] = {
            "domain": lead.company.candidate.domain,
            "name": lead.company.name,
            "platform": lead.company.platform.value,
            "score": lead.qualification.score,
            "status": lead.status.value,
            "is_qualified": lead.qualification.is_qualified,
            "crm_record_id": None,
            "crm_pushed_at": None,
            "payload": lead.model_dump(mode="json"),
        }
        async with self._lock:
            try:
                async with self._session_factory() as session:
                    await session.execute(_insert_stmt(session, values))
                    await session.commit()
            except IntegrityError:
                # ON CONFLICT covers pg/sqlite; belt-and-suspenders path
                logger.info("lead_duplicate_skipped", extra={"domain": values["domain"]})
            except Exception as e:
                raise StorageError(f"failed to save lead {values['domain']}: {e}") from e

    async def exists_by_domain(self, domain: str) -> bool:
        """True if a lead with this domain is already stored."""
        async with self._lock:
            try:
                async with self._session_factory() as session:
                    result = await session.execute(
                        select(LeadRow.id).where(LeadRow.domain == domain)
                    )
                    return result.scalar_one_or_none() is not None
            except Exception as e:
                raise StorageError(f"failed to check domain {domain}: {e}") from e

    async def list_unpushed(self, limit: int = 50) -> list[VerifiedLead]:
        """Qualified leads that were saved but never delivered to the CRM.

        Outbox read side (ADR-006): the caller pushes these and marks
        them via :meth:`mark_crm_pushed`.
        """
        stmt = (
            select(LeadRow)
            .where(
                LeadRow.status == VerificationStatus.PASSED.value,
                LeadRow.is_qualified.is_(True),
                LeadRow.crm_record_id.is_(None),
            )
            .order_by(LeadRow.seq.asc())
            .limit(limit)
        )
        async with self._lock:
            try:
                async with self._session_factory() as session:
                    rows = (await session.execute(stmt)).scalars().all()
            except Exception as e:
                raise StorageError(f"failed to list unpushed leads: {e}") from e
        return [VerifiedLead.model_validate(row.payload) for row in rows]

    async def mark_crm_pushed(self, domain: str, record_id: str) -> None:
        """Record the CRM record id — delivery complete, no more retries."""
        async with self._lock:
            try:
                async with self._session_factory() as session:
                    await session.execute(
                        update(LeadRow)
                        .where(LeadRow.domain == domain)
                        .values(crm_record_id=record_id, crm_pushed_at=func.now())
                    )
                    await session.commit()
            except Exception as e:
                raise StorageError(f"failed to mark {domain} as pushed: {e}") from e

    async def list_recent(
        self, limit: int = 20, status: VerificationStatus | None = None
    ) -> list[LeadSummary]:
        """Most recent leads, optionally filtered by status."""
        stmt = select(LeadRow).order_by(LeadRow.seq.desc()).limit(limit)
        if status is not None:
            stmt = stmt.where(LeadRow.status == status.value)
        try:
            async with self._session_factory() as session:
                rows = (await session.execute(stmt)).scalars().all()
        except Exception as e:
            raise StorageError(f"failed to list leads: {e}") from e
        return [
            LeadSummary(
                domain=row.domain,
                name=row.name,
                platform=Platform(row.platform),
                score=row.score,
                status=VerificationStatus(row.status),
                is_qualified=row.is_qualified,
                created_at=row.created_at,
            )
            for row in rows
        ]
