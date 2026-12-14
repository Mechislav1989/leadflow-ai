"""Storage tests: idempotency, dedup, listings (SQLite in-memory)."""

from __future__ import annotations

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker
from src.contracts import VerificationStatus
from src.storage.repository import SqlLeadRepository

from tests.conftest import make_verified_lead


class TestSqlLeadRepository:
    async def test_save_and_exists(self, session_factory: async_sessionmaker[AsyncSession]) -> None:
        repo = SqlLeadRepository(session_factory)
        lead = make_verified_lead()
        await repo.save(lead)
        assert await repo.exists_by_domain("example.com") is True
        assert await repo.exists_by_domain("other.com") is False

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
