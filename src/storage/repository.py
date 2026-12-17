"""Async repository for leads: idempotent save, dedup, recent listings."""

from __future__ import annotations

from datetime import timedelta
from typing import Any

from sqlalchemy import Connection, delete, inspect, select, text, update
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

from src.contracts import (
    AttemptStatus,
    LeadSummary,
    Platform,
    VerificationStatus,
    VerifiedLead,
)
from src.exceptions import StorageError
from src.logging_conf import get_logger
from src.storage.models import Base, DomainAttemptRow, LeadRow, utcnow_naive

logger = get_logger(__name__)

#: Marker for rows that existed before the CRM-outbox columns were
#: added: they were delivered by the legacy push-at-end-of-run flow,
#: so the outbox must NOT re-push them to Airtable (ADR-009).
LEGACY_OUTBOX_MARKER = "legacy:pre-outbox"

#: Prefix of the synthetic record ids written by the local JSONL CRM
#: (src/crm/local_client.py). Qualified leads carrying them were
#: delivered to a DIFFERENT backend and can be re-delivered to the
#: current one (see reset_legacy_crm_delivery, ADR-010).
LOCAL_CRM_MARKER_PREFIX = "local-"


def build_engine(database_url: str) -> AsyncEngine:
    """Create the async engine for a database URL."""
    return create_async_engine(database_url, echo=False, pool_pre_ping=True)


async def init_db(engine: AsyncEngine) -> None:
    """Create missing tables/columns (demo convenience; prod uses migrations).

    ``create_all`` does not alter existing tables, so databases created
    before the outbox columns (``crm_record_id`` / ``crm_pushed_at``)
    are migrated with ALTER TABLE here; pre-existing rows get the
    legacy marker instead of a NULL outbox id.
    """
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
        await conn.run_sync(_migrate_leads_outbox_columns)


def _migrate_leads_outbox_columns(conn: Connection) -> None:
    """Add outbox columns to an old ``leads`` table, if needed."""
    inspector = inspect(conn)
    if not inspector.has_table(LeadRow.__tablename__):
        return
    existing = {column["name"] for column in inspector.get_columns(LeadRow.__tablename__)}
    if "crm_record_id" not in existing:
        conn.execute(text("ALTER TABLE leads ADD COLUMN crm_record_id VARCHAR(100)"))
        # Rows that predate the outbox were delivered by the legacy
        # flow; the marker keeps the outbox from re-pushing them.
        conn.execute(
            text("UPDATE leads SET crm_record_id = :marker"),
            {"marker": LEGACY_OUTBOX_MARKER},
        )
        logger.info("migration_added_crm_record_id", extra={"marker": LEGACY_OUTBOX_MARKER})
    if "crm_pushed_at" not in existing:
        column_type = "TIMESTAMP" if conn.dialect.name == "postgresql" else "DATETIME"
        conn.execute(text(f"ALTER TABLE leads ADD COLUMN crm_pushed_at {column_type}"))
        logger.info("migration_added_crm_pushed_at")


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
    return sqlalchemy_insert(LeadRow).values(**values)


def sqlalchemy_insert(*args: Any, **kwargs: Any) -> Insert:  # pragma: no cover
    """Fallback INSERT for unhandled dialects (never hit in practice)."""
    from sqlalchemy import insert

    return insert(*args, **kwargs)


class SqlLeadRepository:
    """LeadRepository implementation over SQLAlchemy async sessions."""

    def __init__(self, session_factory: async_sessionmaker[AsyncSession]) -> None:
        self._session_factory = session_factory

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
        try:
            async with self._session_factory() as session:
                result = await session.execute(select(LeadRow.id).where(LeadRow.domain == domain))
                return result.scalar_one_or_none() is not None
        except Exception as e:
            raise StorageError(f"failed to check domain {domain}: {e}") from e

    async def list_all_domains(self, limit: int = 10_000) -> set[str]:
        """All stored lead domains (exclusion set for discovery)."""
        try:
            async with self._session_factory() as session:
                rows = await session.execute(select(LeadRow.domain).limit(limit))
                return {row[0] for row in rows}
        except Exception as e:
            raise StorageError(f"failed to list lead domains: {e}") from e

    async def list_unpushed(self, limit: int = 50) -> list[VerifiedLead]:
        """Qualified leads that were saved but never delivered to the CRM.

        Outbox read side: the caller pushes these and marks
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
        try:
            async with self._session_factory() as session:
                rows = (await session.execute(stmt)).scalars().all()
        except Exception as e:
            raise StorageError(f"failed to list unpushed leads: {e}") from e
        return [VerifiedLead.model_validate(row.payload) for row in rows]

    async def mark_crm_pushed(self, domain: str, record_id: str) -> None:
        """Record the CRM record id — delivery complete, no more retries."""
        try:
            async with self._session_factory() as session:
                await session.execute(
                    update(LeadRow)
                    .where(LeadRow.domain == domain)
                    .values(crm_record_id=record_id, crm_pushed_at=func_now())
                )
                await session.commit()
        except Exception as e:
            raise StorageError(f"failed to mark {domain} as pushed: {e}") from e

    async def delete_all(self) -> int:
        """Delete every stored lead.

        ``python -m src reset-demo`` uses this to make discovery see
        all domains as fresh again, so a camera run repeats the full
        flow (find -> enrich -> qualify -> push). Returns the number
        of deleted rows.
        """
        try:
            async with self._session_factory() as session:
                result = await session.execute(delete(LeadRow))
                await session.commit()
                return int(getattr(result, "rowcount", 0) or 0)
        except Exception as e:
            raise StorageError(f"failed to delete leads: {e}") from e

    async def reset_legacy_crm_delivery(self) -> int:
        """Null delivery markers written by a different CRM backend.

        When the CRM switches (e.g. local JSONL -> Airtable), qualified
        leads keep their old ``local-...`` / ``legacy:...`` markers, so
        the outbox considers them delivered and never re-pushes them.
        This method clears ONLY those legacy markers — real Airtable
        ids (``rec...``) and unqualified rows are left untouched — so
        the next run (or ``redeliver_outbox``) delivers them to the
        CURRENT backend. Returns the number of reset rows.
        """
        stmt = (
            update(LeadRow)
            .where(
                LeadRow.is_qualified.is_(True),
                LeadRow.crm_record_id.like(f"{LOCAL_CRM_MARKER_PREFIX}%")
                | LeadRow.crm_record_id.like(f"{LEGACY_OUTBOX_MARKER}%"),
            )
            .values(crm_record_id=None, crm_pushed_at=None)
        )
        try:
            async with self._session_factory() as session:
                result = await session.execute(stmt)
                await session.commit()
                # rowcount is CursorResult-specific on old SQLAlchemy
                # stubs; guarded getattr keeps mypy --strict happy.
                return int(getattr(result, "rowcount", 0) or 0)
        except Exception as e:
            raise StorageError(f"failed to reset legacy CRM markers: {e}") from e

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


def func_now() -> Any:
    """SQL ``now()`` for update statements (dialect-portable enough)."""
    from sqlalchemy import func

    return func.now()


class SqlDomainAttemptStore:
    """DomainAttemptStore implementation: upsert on every negative outcome."""

    def __init__(self, session_factory: async_sessionmaker[AsyncSession]) -> None:
        self._session_factory = session_factory

    async def record_attempt(self, domain: str, status: AttemptStatus) -> None:
        """Insert or bump the attempt counter for a domain."""
        now = utcnow_naive()
        stmt: Insert
        try:
            async with self._session_factory() as session:
                dialect = session.bind.dialect.name if session.bind is not None else ""
                if dialect == "postgresql":
                    stmt = (
                        pg_insert(DomainAttemptRow)
                        .values(domain=domain, status=status.value, attempts=1, last_attempt_at=now)
                        .on_conflict_do_update(
                            index_elements=["domain"],
                            set_={
                                "status": status.value,
                                "attempts": DomainAttemptRow.attempts + 1,
                                "last_attempt_at": now,
                            },
                        )
                    )
                elif dialect == "sqlite":
                    stmt = (
                        sqlite_insert(DomainAttemptRow)
                        .values(domain=domain, status=status.value, attempts=1, last_attempt_at=now)
                        .on_conflict_do_update(
                            index_elements=["domain"],
                            set_={
                                "status": status.value,
                                "attempts": DomainAttemptRow.attempts + 1,
                                "last_attempt_at": now,
                            },
                        )
                    )
                else:  # pragma: no cover — demo stack is sqlite/postgres
                    raise StorageError(f"unsupported dialect: {dialect!r}")
                await session.execute(stmt)
                await session.commit()
        except Exception as e:
            raise StorageError(f"failed to record attempt for {domain}: {e}") from e

    async def delete_all(self) -> int:
        """Delete every attempt row.

        Clears the discovery cooldown together with the leads table;
        returns the number of deleted rows.
        """
        try:
            async with self._session_factory() as session:
                result = await session.execute(delete(DomainAttemptRow))
                await session.commit()
                return int(getattr(result, "rowcount", 0) or 0)
        except Exception as e:
            raise StorageError(f"failed to delete attempts: {e}") from e

    async def list_cooling_domains(self, cooldown: timedelta, limit: int = 10_000) -> set[str]:
        """Domains whose last attempt is inside the cooldown window."""
        cutoff = utcnow_naive() - cooldown
        try:
            async with self._session_factory() as session:
                rows = await session.execute(
                    select(DomainAttemptRow.domain)
                    .where(DomainAttemptRow.last_attempt_at > cutoff)
                    .limit(limit)
                )
                return {row[0] for row in rows}
        except Exception as e:
            raise StorageError(f"failed to list cooling domains: {e}") from e
