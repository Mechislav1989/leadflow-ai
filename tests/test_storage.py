"""Storage tests: idempotency, dedup, listings, attempts, outbox migration."""

from __future__ import annotations

from datetime import timedelta
from pathlib import Path

from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker
from src.contracts import AttemptStatus, VerificationStatus
from src.storage.models import DomainAttemptRow, utcnow_naive
from src.storage.repository import (
    LEGACY_OUTBOX_MARKER,
    SqlDomainAttemptStore,
    SqlLeadRepository,
    build_engine,
    init_db,
)

from tests.conftest import make_verified_lead


class TestSqlLeadRepository:
    async def test_save_and_exists(self, session_factory: async_sessionmaker[AsyncSession]) -> None:
        repo = SqlLeadRepository(session_factory)
        lead = make_verified_lead()
        await repo.save(lead)
        assert await repo.exists_by_domain("example.com") is True
        assert await repo.exists_by_domain("other.com") is False

    async def test_list_all_domains(
        self, session_factory: async_sessionmaker[AsyncSession]
    ) -> None:
        repo = SqlLeadRepository(session_factory)
        await repo.save(make_verified_lead(domain="a.com"))
        await repo.save(make_verified_lead(domain="b.com"))
        assert await repo.list_all_domains() == {"a.com", "b.com"}

    async def test_save_is_idempotent_for_same_domain(
        self, session_factory: async_sessionmaker[AsyncSession]
    ) -> None:
        repo = SqlLeadRepository(session_factory)
        first = make_verified_lead()
        second = make_verified_lead(
            qualification=make_verified_lead().qualification.model_copy(update={"score": 42})
        )
        await repo.save(first)
        await repo.save(second)  # same domain, must not raise or duplicate
        items = await repo.list_recent(limit=10)
        assert len(items) == 1
        assert items[0].domain == "example.com"

    async def test_list_recent_orders_and_filters(
        self, session_factory: async_sessionmaker[AsyncSession]
    ) -> None:
        repo = SqlLeadRepository(session_factory)
        for domain in ("a.com", "b.com", "c.com"):
            status = (
                VerificationStatus.NEEDS_REVIEW if domain == "b.com" else VerificationStatus.PASSED
            )
            await repo.save(make_verified_lead(domain=domain, status=status))

        all_leads = await repo.list_recent(limit=10)
        assert [lead.domain for lead in all_leads] == ["c.com", "b.com", "a.com"]

        passed_only = await repo.list_recent(limit=10, status=VerificationStatus.PASSED)
        assert [lead.domain for lead in passed_only] == ["c.com", "a.com"]

    async def test_summary_fields_roundtrip(
        self, session_factory: async_sessionmaker[AsyncSession]
    ) -> None:
        repo = SqlLeadRepository(session_factory)
        await repo.save(make_verified_lead())
        items = await repo.list_recent(limit=1)
        item = items[0]
        assert item.platform.value == "shopify"
        assert item.score == 80
        assert item.status is VerificationStatus.PASSED
        assert item.is_qualified is True
        assert item.name == "Test Shop"

    async def test_list_unpushed_returns_only_qualified_passed(
        self, session_factory: async_sessionmaker[AsyncSession]
    ) -> None:
        repo = SqlLeadRepository(session_factory)
        await repo.save(make_verified_lead(domain="good.com"))  # qualified + passed
        await repo.save(
            make_verified_lead(domain="review.com", status=VerificationStatus.NEEDS_REVIEW)
        )  # qualified but needs_review -> never pushed, not retryable
        await repo.save(
            make_verified_lead(
                domain="weak.com",
                qualification=make_verified_lead().qualification.model_copy(
                    update={"is_qualified": False}
                ),
            )
        )  # not qualified -> not retryable
        pending = await repo.list_unpushed()
        assert [lead.company.candidate.domain for lead in pending] == ["good.com"]

    async def test_mark_crm_pushed_excludes_from_unpushed(
        self, session_factory: async_sessionmaker[AsyncSession]
    ) -> None:
        repo = SqlLeadRepository(session_factory)
        await repo.save(make_verified_lead(domain="good.com"))
        await repo.mark_crm_pushed("good.com", "rec-123")
        assert await repo.list_unpushed() == []
        # a duplicate delivery attempt for the same domain is idempotent
        await repo.mark_crm_pushed("good.com", "rec-456")

    async def test_unpushed_roundtrip_restores_full_lead(
        self, session_factory: async_sessionmaker[AsyncSession]
    ) -> None:
        repo = SqlLeadRepository(session_factory)
        lead = make_verified_lead(domain="roundtrip.com")
        await repo.save(lead)
        pending = await repo.list_unpushed()
        assert len(pending) == 1
        restored = pending[0]
        assert restored.company.candidate.domain == "roundtrip.com"
        assert restored.company.platform.value == "shopify"
        assert restored.qualification.score == 80
        assert restored.status is VerificationStatus.PASSED

    async def test_reset_legacy_crm_delivery_clears_other_backend_markers(
        self, session_factory: async_sessionmaker[AsyncSession]
    ) -> None:
        """After a JSONL -> Airtable switch, local-/legacy- markers are
        cleared so the outbox re-delivers qualified leads (ADR-010)."""
        repo = SqlLeadRepository(session_factory)
        await repo.save(make_verified_lead(domain="jsonl.com"))
        await repo.save(make_verified_lead(domain="oldflow.com"))
        await repo.save(make_verified_lead(domain="airtable.com"))
        await repo.mark_crm_pushed("jsonl.com", "local-450038fb0ad5")
        await repo.mark_crm_pushed("oldflow.com", LEGACY_OUTBOX_MARKER)
        await repo.mark_crm_pushed("airtable.com", "recXYZ987654")

        reset = await repo.reset_legacy_crm_delivery()

        assert reset == 2
        pending = [lead.company.candidate.domain for lead in await repo.list_unpushed()]
        # airtable.com keeps its real rec-id — only legacy markers cleared.
        assert sorted(pending) == ["jsonl.com", "oldflow.com"]

    async def test_reset_keeps_airtable_ids_and_unqualified_rows(
        self, session_factory: async_sessionmaker[AsyncSession]
    ) -> None:
        repo = SqlLeadRepository(session_factory)
        await repo.save(make_verified_lead(domain="delivered.com"))
        await repo.save(
            make_verified_lead(
                domain="weak.com",
                qualification=make_verified_lead().qualification.model_copy(
                    update={"is_qualified": False}
                ),
            )
        )
        await repo.mark_crm_pushed("delivered.com", "recXYZ987654")
        # Simulate a stale marker on the unqualified row (should be kept:
        # only qualified rows are re-deliverable).
        await repo.mark_crm_pushed("weak.com", "local-stale")

        reset = await repo.reset_legacy_crm_delivery()

        assert reset == 0  # rec-id untouched, weak.com not qualified
        assert await repo.list_unpushed() == []

    async def test_reset_with_nothing_to_do_returns_zero(
        self, session_factory: async_sessionmaker[AsyncSession]
    ) -> None:
        repo = SqlLeadRepository(session_factory)
        assert await repo.reset_legacy_crm_delivery() == 0

    async def test_delete_all_clears_leads_and_returns_count(
        self, session_factory: async_sessionmaker[AsyncSession]
    ) -> None:
        """reset-demo: every lead disappears, discovery sees all
        domains as fresh again."""
        repo = SqlLeadRepository(session_factory)
        await repo.save(make_verified_lead(domain="a.com"))
        await repo.save(make_verified_lead(domain="b.com"))
        assert await repo.delete_all() == 2
        assert await repo.list_all_domains() == set()
        assert await repo.exists_by_domain("a.com") is False

    async def test_delete_all_on_empty_table_returns_zero(
        self, session_factory: async_sessionmaker[AsyncSession]
    ) -> None:
        repo = SqlLeadRepository(session_factory)
        assert await repo.delete_all() == 0


class TestDomainAttemptStore:
    async def test_delete_all_clears_the_cooldown(
        self, session_factory: async_sessionmaker[AsyncSession]
    ) -> None:
        """reset-demo: cooling domains must not survive the reset."""
        store = SqlDomainAttemptStore(session_factory)
        await store.record_attempt("cooling.com", AttemptStatus.NOT_QUALIFIED)
        assert await store.list_cooling_domains(timedelta(days=7)) == {"cooling.com"}
        assert await store.delete_all() == 1
        assert await store.list_cooling_domains(timedelta(days=7)) == set()

    async def test_record_attempt_upserts_and_counts(
        self, session_factory: async_sessionmaker[AsyncSession]
    ) -> None:
        store = SqlDomainAttemptStore(session_factory)
        await store.record_attempt("down.com", AttemptStatus.UNREACHABLE)
        await store.record_attempt("down.com", AttemptStatus.REJECTED)  # upsert, not insert
        async with session_factory() as session:
            rows = (
                await session.execute(text("SELECT domain, status, attempts FROM domain_attempts"))
            ).all()
        assert rows == [("down.com", "rejected", 2)]

    async def test_cooling_domains_respect_the_window(
        self, session_factory: async_sessionmaker[AsyncSession]
    ) -> None:
        async with session_factory() as session:
            session.add_all(
                [
                    DomainAttemptRow(
                        domain="fresh.com",
                        status="rejected",
                        attempts=1,
                        last_attempt_at=utcnow_naive() - timedelta(days=1),
                    ),
                    DomainAttemptRow(
                        domain="stale.com",
                        status="rejected",
                        attempts=1,
                        last_attempt_at=utcnow_naive() - timedelta(days=30),
                    ),
                ]
            )
            await session.commit()

        store = SqlDomainAttemptStore(session_factory)
        assert await store.list_cooling_domains(cooldown=timedelta(days=7)) == {"fresh.com"}


_LEGACY_LEADS_DDL = """
CREATE TABLE leads (
    seq INTEGER PRIMARY KEY AUTOINCREMENT,
    id VARCHAR(36) UNIQUE,
    domain VARCHAR(253) UNIQUE,
    name VARCHAR(200),
    platform VARCHAR(20),
    score INTEGER,
    status VARCHAR(20),
    is_qualified BOOLEAN,
    payload JSON,
    created_at DATETIME DEFAULT CURRENT_TIMESTAMP
)
"""


class TestOutboxMigration:
    async def test_old_database_gets_columns_and_legacy_marker(self, tmp_path: Path) -> None:
        """A DB created before the outbox columns must migrate in place.

        Pre-existing rows were delivered by the legacy push-at-end-of-run
        flow; the marker keeps the outbox from re-pushing them to
        Airtable (ADR-009).
        """
        db_url = f"sqlite+aiosqlite:///{tmp_path / 'legacy.db'}"
        engine = build_engine(db_url)
        async with engine.begin() as conn:
            await conn.execute(text(_LEGACY_LEADS_DDL))
            await conn.execute(
                text(
                    "INSERT INTO leads (id, domain, name, platform, score, status,"
                    " is_qualified, payload) VALUES ('u1', 'old.com', 'Old', 'shopify',"
                    " 80, 'passed', 1, '{}')"
                )
            )

        await init_db(engine)  # create_all is a no-op for existing tables
        session_factory: async_sessionmaker[AsyncSession] = async_sessionmaker(
            engine, expire_on_commit=False
        )
        async with session_factory() as session:
            columns = {
                row[0]
                for row in await session.execute(
                    text("SELECT name FROM pragma_table_info('leads')")
                )
            }
            record_id = (
                await session.execute(
                    text("SELECT crm_record_id FROM leads WHERE domain='old.com'")
                )
            ).scalar_one_or_none()
        assert {"crm_record_id", "crm_pushed_at"} <= columns
        assert record_id == LEGACY_OUTBOX_MARKER

        # legacy row is NOT re-pushed by the outbox
        repo = SqlLeadRepository(session_factory)
        assert await repo.list_unpushed() == []
        # a fresh qualified lead still lands in the outbox normally
        await repo.save(make_verified_lead(domain="new.com"))
        assert [lead.company.candidate.domain for lead in await repo.list_unpushed()] == ["new.com"]
        await engine.dispose()
