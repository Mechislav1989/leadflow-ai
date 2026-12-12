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
from sqlalchemy.pool import StaticPool
from src.contracts import (
    Candidate,
    DiscoverySource,
    EnrichedCompany,
    EvidenceItem,
    LeadQualification,
    LeadSummary,
    Platform,
    VerificationStatus,
    VerifiedLead,
    domain_from_url,
    utcnow,
)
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
    has_chat_widget: bool = True,
    catalog_size: int | None = 12,
    excerpt: str = "Delivery and shipping worldwide. Add to cart.",
    fetch_errors: list[str] | None = None,
) -> EnrichedCompany:
    """Build an EnrichedCompany with sensible defaults."""
    return EnrichedCompany(
        candidate=candidate or make_candidate(),
        name=name,
        platform=platform,
        has_contact_page=has_contact_page,
        has_chat_widget=has_chat_widget,
        estimated_catalog_size=catalog_size,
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


class FakeCRM:
    """CRM stub recording pushed domains."""

    def __init__(self) -> None:
        self.pushed: list[str] = []

    async def push(self, lead: VerifiedLead) -> str:
        """Record the lead and return a synthetic id."""
        self.pushed.append(lead.company.candidate.domain)
        return f"rec-{len(self.pushed)}"


class FakeRepo:
    """In-memory LeadRepository for unit tests."""

    def __init__(self, existing_domains: set[str] | None = None) -> None:
        self.domains: set[str] = set(existing_domains or set())
        self.saved: list[VerifiedLead] = []

    async def save(self, lead: VerifiedLead) -> None:
        """Store a lead in memory."""
        self.domains.add(lead.company.candidate.domain)
        self.saved.append(lead)

    async def exists_by_domain(self, domain: str) -> bool:
        """True if the domain was seen."""
        return domain in self.domains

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

    def __init__(self, status_code: int) -> None:
        super().__init__(f"HTTP {status_code}")
        self.response = SimpleNamespace(status_code=status_code)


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
async def session_factory() -> AsyncIterator[async_sessionmaker[AsyncSession]]:
    """SQLite in-memory engine with created schema (single shared connection)."""
    engine = create_async_engine(
        "sqlite+aiosqlite://",
        poolclass=StaticPool,
        connect_args={"check_same_thread": False},
    )
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    factory = async_sessionmaker(engine, expire_on_commit=False)
    yield factory
    await engine.dispose()
