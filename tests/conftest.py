"""Shared pytest fixtures: sample HTML, model factories, fakes, sqlite."""

from __future__ import annotations

from collections.abc import AsyncIterator
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest
from sqlalchemy.ext.asyncio import (
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)
from src.contracts import (
    Candidate,
    CatalogSizeSource,
    DiscoverySource,
    EnrichedCompany,
    EvidenceItem,
    LeadQualification,
    LeadSummary,
    OutreachDraft,
    Platform,
    VerificationStatus,
    VerifiedLead,
    domain_from_url,
    utcnow,
)
from src.exceptions import CRMError, OutreachError
from src.storage.models import Base

FIXTURES = Path(__file__).parent / "fixtures"


def read_fixture(name: str) -> str:
    """Load a fixture file from tests/fixtures."""
    return (FIXTURES / name).read_text(encoding="utf-8")


def make_candidate(url: str = "https://example.com") -> Candidate:
    """Build a valid Candidate for the given URL."""
    return Candidate(
        url=url,
        domain=domain_from_url(url),
        discovered_via=DiscoverySource.SEED,
        discovered_at=utcnow(),
    )


def make_enriched(
    candidate: Candidate | None = None,
    name: str | None = "Test Shop",
    platform: Platform = Platform.SHOPIFY,
    has_contact_page: bool = True,
    contact_email: str | None = None,
    has_chat_widget: bool = True,
    catalog_size: int | None = 12,
    excerpt: str = "Delivery and shipping worldwide. Add to cart.",
    fetch_errors: list[str] | None = None,
    has_ecommerce_signals: bool = True,
    fetched_urls: list[str] | None = None,
    catalog_source: CatalogSizeSource | None = None,
) -> EnrichedCompany:
    """Build an EnrichedCompany with sensible defaults.

    By default the company "was" fetched on its main page plus a
    contact page, so verification rules that check fetched_urls pass.
    """
    active_candidate = candidate or make_candidate()
    if fetched_urls is None:
        base = str(active_candidate.url)
        fetched_urls = [base, f"{base}/contact"]
    return EnrichedCompany(
        candidate=active_candidate,
        name=name,
        platform=platform,
        has_contact_page=has_contact_page,
        contact_email=contact_email,
        has_chat_widget=has_chat_widget,
        estimated_catalog_size=catalog_size,
        catalog_size_source=catalog_source
        or (CatalogSizeSource.HOMEPAGE_LINKS if catalog_size is not None else None),
        has_ecommerce_signals=has_ecommerce_signals,
        fetched_urls=fetched_urls,
        raw_text_excerpt=excerpt,
        fetched_at=utcnow(),
        fetch_errors=fetch_errors or [],
    )


def make_qualification(
    is_qualified: bool = True,
    score: int = 80,
    evidence_urls: list[str] | None = None,
    missing: list[str] | None = None,
) -> LeadQualification:
    """Build a LeadQualification; evidence cites the given URLs."""
    urls = evidence_urls if evidence_urls is not None else ["https://example.com/"]
    evidence = [
        EvidenceItem(claim=f"Claim {index}", source_url=url, excerpt=None)
        for index, url in enumerate(urls)
    ]
    return LeadQualification(
        is_qualified=is_qualified,
        score=score,
        reasons=[f"Reason {i}" for i in range(len(evidence))] or ["fit profile"],
        evidence=evidence,
        missing_information=missing or ["employee count is not public"],
    )


def make_verified_lead(
    company: EnrichedCompany | None = None,
    qualification: LeadQualification | None = None,
    status: VerificationStatus = VerificationStatus.PASSED,
    domain: str | None = None,
) -> VerifiedLead:
    """Build a VerifiedLead with defaults (domain override for dedup tests)."""
    enriched = company or make_enriched()
    if domain is not None:
        candidate = Candidate(
            url=f"https://{domain}",
            domain=domain,
            discovered_via=enriched.candidate.discovered_via,
            discovered_at=enriched.candidate.discovered_at,
        )
        enriched = enriched.model_copy(update={"candidate": candidate})
    return VerifiedLead(
        company=enriched,
        qualification=qualification or make_qualification(),
        status=status,
        rejection_reasons=[],
        verified_at=utcnow(),
    )


class FakeQualifier:
    """Qualifier stub returning per-domain or default results."""

    def __init__(
        self,
        results: dict[str, LeadQualification] | None = None,
        default: LeadQualification | None = None,
    ) -> None:
        self._results = results or {}
        self._default = default
        self.calls: list[str] = []

    async def qualify(self, company: EnrichedCompany) -> LeadQualification:
        """Return the configured result for a domain."""
        self.calls.append(company.candidate.domain)
        if company.candidate.domain in self._results:
            return self._results[company.candidate.domain]
        if self._default is not None:
            return self._default
        raise AssertionError(f"no result configured for {company.candidate.domain}")


class FakeOutreach:
    """OutreachWriter stub recording drafted domains."""

    def __init__(self, fail_domains: set[str] | None = None) -> None:
        self.fail_domains = fail_domains or set()
        self.calls: list[str] = []

    async def draft(self, lead: VerifiedLead) -> OutreachDraft:
        """Return a canned draft (or raise for configured failures)."""
        domain = lead.company.candidate.domain
        self.calls.append(domain)
        if domain in self.fail_domains:
            raise OutreachError(f"outreach failed for {domain}")
        return OutreachDraft(
            subject=f"Automation idea for {lead.company.name or domain}",
            body=f"Hi {lead.company.name or domain} team, ...",
            generated_by="fake",
        )


class FakeCRM:
    """CRM stub recording pushed domains and drafts."""

    def __init__(self, fail_domains: set[str] | None = None) -> None:
        self.pushed: list[str] = []
        self.drafts: dict[str, object] = {}
        self.fail_domains = fail_domains or set()

    async def push(self, lead: VerifiedLead, draft: OutreachDraft | None = None) -> str:
        """Record the lead and return a synthetic id."""
        domain = lead.company.candidate.domain
        if domain in self.fail_domains:
            raise CRMError(f"CRM push failed for {domain}")
        self.pushed.append(domain)
        self.drafts[domain] = draft
        return f"rec-{len(self.pushed)}"


class FakeRepo:
    """In-memory LeadRepository for unit tests (with CRM outbox state)."""

    def __init__(self, existing_domains: set[str] | None = None) -> None:
        self.domains: set[str] = set(existing_domains or set())
        self.saved: list[VerifiedLead] = []
        self.crm_record_ids: dict[str, str] = {}

    async def save(self, lead: VerifiedLead) -> None:
        """Store a lead in memory."""
        self.domains.add(lead.company.candidate.domain)
        self.saved.append(lead)

    async def exists_by_domain(self, domain: str) -> bool:
        """True if the domain was seen."""
        return domain in self.domains

    async def list_all_domains(self, limit: int = 10_000) -> set[str]:
        """All stored domains (exclusion set for discovery)."""
        return set(self.domains)

    async def list_unpushed(self, limit: int = 50) -> list[VerifiedLead]:
        """Saved, qualified, passed leads without a CRM record id."""
        return [
            lead
            for lead in self.saved
            if lead.status is VerificationStatus.PASSED
            and lead.qualification.is_qualified
            and lead.company.candidate.domain not in self.crm_record_ids
        ][:limit]

    async def mark_crm_pushed(self, domain: str, record_id: str) -> None:
        """Record delivery."""
        self.crm_record_ids[domain] = record_id

    async def reset_legacy_crm_delivery(self) -> int:
        """Drop markers written by a different backend (local-/legacy:)."""
        stale = [
            domain
            for domain, record_id in self.crm_record_ids.items()
            if record_id.startswith(("local-", "legacy:"))
        ]
        for domain in stale:
            del self.crm_record_ids[domain]
        return len(stale)

    async def list_recent(
        self, limit: int = 20, status: VerificationStatus | None = None
    ) -> list[LeadSummary]:
        """Return saved leads as summaries."""
        return [
            LeadSummary(
                domain=lead.company.candidate.domain,
                name=lead.company.name,
                platform=lead.company.platform,
                score=lead.qualification.score,
                status=lead.status,
                is_qualified=lead.qualification.is_qualified,
                created_at=lead.verified_at,
            )
            for lead in self.saved[:limit]
            if status is None or lead.status is status
        ]


class FakeHTTPError(Exception):
    """Duck-typed requests.HTTPError for Airtable retry tests."""

    def __init__(self, status_code: int, body: str = "") -> None:
        super().__init__(f"HTTP {status_code}")
        self.response = SimpleNamespace(status_code=status_code, text=body)


@pytest.fixture
def candidate() -> Candidate:
    """Default candidate for example.com."""
    return make_candidate()


@pytest.fixture
def shopify_html() -> str:
    """Sample Shopify store page."""
    return read_fixture("shopify.html")


@pytest.fixture
def woocommerce_html() -> str:
    """Sample WooCommerce store page."""
    return read_fixture("woocommerce.html")


@pytest.fixture
async def http_client() -> AsyncIterator[httpx.AsyncClient]:
    """Fresh httpx client (transport is intercepted by respx in tests)."""
    async with httpx.AsyncClient() as client:
        yield client


@pytest.fixture
async def session_factory(tmp_path: Path) -> AsyncIterator[async_sessionmaker[AsyncSession]]:
    """File-backed SQLite with created schema.

    Unlike in-memory StaticPool (ONE shared connection for all
    sessions, where concurrent commits clobber each other), every
    session here gets its own pooled connection and SQLite file
    locking serializes the writers — the same concurrency model as
    the production repository (see src/storage/repository.py).
    """
    engine = create_async_engine(f"sqlite+aiosqlite:///{tmp_path / 'test.db'}")
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    factory = async_sessionmaker(engine, expire_on_commit=False)
    yield factory
    await engine.dispose()
