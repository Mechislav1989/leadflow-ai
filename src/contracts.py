"""Domain contracts: Pydantic models and service interfaces."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from enum import StrEnum
from typing import Annotated, Protocol
from urllib.parse import urlparse

from pydantic import BaseModel, ConfigDict, Field, HttpUrl, field_validator, model_validator

Domain = Annotated[str, Field(min_length=3, max_length=253, pattern=r"^[a-z0-9.-]+$")]


def utcnow() -> datetime:
    """Current UTC time (single helper so all modules agree)."""
    return datetime.now(UTC)


def domain_from_url(url: str) -> str:
    """Derive a normalized domain: hostname, lowercase, no ``www.``."""
    host = (urlparse(url).hostname or "").lower()
    if not host:
        raise ValueError(f"URL has no host: {url!r}")
    return host.removeprefix("www.")


class Platform(StrEnum):
    """E-commerce platform detected on the site."""

    SHOPIFY = "shopify"
    WOOCOMMERCE = "woocommerce"
    CUSTOM = "custom"
    UNKNOWN = "unknown"


class CatalogSizeSource(StrEnum):
    """How the catalog size was estimated."""

    SHOPIFY_PRODUCTS_JSON = "shopify_products_json"
    HOMEPAGE_LINKS = "homepage_links"


class DiscoverySource(StrEnum):
    """How a candidate URL was found."""

    SEED = "seed"
    SEARCH = "search"


class VerificationStatus(StrEnum):
    """Outcome of the verification layer."""

    PASSED = "passed"
    NEEDS_REVIEW = "needs_review"
    REJECTED = "rejected"


class AttemptStatus(StrEnum):
    """Negative outcome of one pipeline attempt on a domain.

    Tracked in the attempts table so discovery can skip recently failed
    domains for ``discovery_cooldown_days`` instead of re-spending
    fetches and LLM calls on them every daily run.
    """

    UNREACHABLE = "unreachable"  # enrichment failed (site down / robots)
    REJECTED = "rejected"  # verification hard rules rejected the lead
    NOT_QUALIFIED = "not_qualified"  # scored below the bar


class Candidate(BaseModel):
    """Discovery result: a URL before enrichment.

    Invariant: ``domain`` must equal the normalized host of ``url``.
    Use :func:`domain_from_url` when constructing a Candidate.
    ``source_query`` records which search query found the candidate
    (None for seed/manual sources) — used for traceability in logs and CRM.
    """

    model_config = ConfigDict(frozen=True)

    url: HttpUrl
    domain: Domain
    discovered_via: DiscoverySource
    discovered_at: datetime
    source_query: str | None = Field(default=None, max_length=300)

    @field_validator("domain")
    @classmethod
    def normalize_domain(cls, v: str) -> str:
        """Lowercase and strip the ``www.`` prefix."""
        return v.removeprefix("www.").lower()

    @model_validator(mode="after")
    def check_domain_matches_url(self) -> Candidate:
        """Ensure domain is derived from url (single source of truth)."""
        host = (self.url.host or "").removeprefix("www.").lower()
        if host != self.domain:
            raise ValueError(f"domain {self.domain!r} does not match url host {host!r}")
        return self


class EvidenceItem(BaseModel):
    """A verifiable claim about a lead, with its public source."""

    model_config = ConfigDict(frozen=True)

    claim: str = Field(min_length=1, max_length=300)
    source_url: HttpUrl
    excerpt: str | None = Field(default=None, max_length=300)


class EnrichedCompany(BaseModel):
    """Company data collected from its public pages."""

    model_config = ConfigDict(frozen=True)

    candidate: Candidate
    name: str | None = Field(default=None, max_length=200)
    platform: Platform
    has_contact_page: bool = False
    #: Public general-purpose contact e-mail (info@, hello@, ...) found in
    #: a mailto: link on the homepage or the contact page. Role addresses
    #: only — personal mailboxes are out of scope (privacy non-goal).
    contact_email: str | None = Field(default=None, max_length=254)
    has_chat_widget: bool = False
    estimated_catalog_size: int | None = Field(default=None, ge=0)
    catalog_size_source: CatalogSizeSource | None = None
    has_ecommerce_signals: bool = False
    fetched_urls: list[HttpUrl] = Field(default_factory=list, max_length=20)
    raw_text_excerpt: str = Field(default="", max_length=2000)
    fetched_at: datetime
    fetch_errors: list[str] = Field(default_factory=list)

    @field_validator("raw_text_excerpt")
    @classmethod
    def squeeze_whitespace(cls, v: str) -> str:
        """Collapse all whitespace runs into single spaces."""
        return " ".join(v.split())


class LeadQualification(BaseModel):
    """Qualification result produced by an LLM or the heuristic provider."""

    model_config = ConfigDict(frozen=True)

    is_qualified: bool
    score: int = Field(ge=0, le=100)
    reasons: list[str] = Field(default_factory=list, max_length=10)
    evidence: list[EvidenceItem] = Field(default_factory=list, max_length=10)
    missing_information: list[str] = Field(default_factory=list, max_length=10)


class VerifiedLead(BaseModel):
    """A lead after the verification layer has checked the qualification.

    ``outreach_draft`` is set by the orchestrator before the lead is
    saved, so the email travels inside the lead payload and CRM retries
    reuse the stored draft instead of paying for a new LLM call
     . ``None`` for everything that is not pushed to the CRM.
    """

    model_config = ConfigDict(frozen=True)

    company: EnrichedCompany
    qualification: LeadQualification
    status: VerificationStatus
    rejection_reasons: list[str] = Field(default_factory=list)
    verified_at: datetime
    outreach_draft: OutreachDraft | None = None


class OutreachDraft(BaseModel):
    """A personalized outreach email draft for a qualified lead.

    Generated by the AI step (LLM) or a deterministic template in
    demo mode; stored next to the lead in the CRM.
    """

    model_config = ConfigDict(frozen=True)

    subject: str = Field(min_length=1, max_length=200)
    body: str = Field(min_length=1, max_length=4000)
    generated_by: str = Field(min_length=1, max_length=50)


class LeadSummary(BaseModel):
    """Compact lead representation for lists and the API."""

    model_config = ConfigDict(frozen=True)

    domain: Domain
    name: str | None
    platform: Platform
    score: int = Field(ge=0, le=100)
    status: VerificationStatus
    is_qualified: bool
    created_at: datetime


# --- Service interfaces (one public method per Protocol, async I/O) ---


class DiscoveryProvider(Protocol):
    """Finds candidate URLs.

    ``exclude_domains`` (known leads + domains cooling down after a
    failed attempt) must be filtered BEFORE the result is cut to
    ``limit``, so rejected domains do not occupy slots of every run.
    """

    async def discover(
        self, limit: int, *, exclude_domains: set[str] | None = None
    ) -> list[Candidate]: ...


class WebSearchProvider(Protocol):
    """One web-search backend (DuckDuckGo HTML, Serper API, ...).

    Implementations run every configured query once, merge the results
    and return up to ``limit`` unique candidates with ``source_query``
    set for traceability. A query that fails is logged and skipped —
    it must not break the other queries.
    """

    async def search(self, limit: int) -> list[Candidate]: ...


class Enricher(Protocol):
    """Fetches public signals for a candidate."""

    async def enrich(self, candidate: Candidate) -> EnrichedCompany: ...


class Qualifier(Protocol):
    """Scores a company against the target profile."""

    async def qualify(self, company: EnrichedCompany) -> LeadQualification: ...


class Verifier(Protocol):
    """Independently checks a qualification (do not trust the LLM)."""

    async def verify(
        self, company: EnrichedCompany, qualification: LeadQualification
    ) -> VerifiedLead: ...


class LeadRepository(Protocol):
    """Persistent lead storage."""

    async def save(self, lead: VerifiedLead) -> None: ...

    async def exists_by_domain(self, domain: str) -> bool: ...

    async def list_all_domains(self, limit: int = 10_000) -> set[str]: ...

    async def list_unpushed(self, limit: int = 50) -> list[VerifiedLead]: ...

    async def mark_crm_pushed(self, domain: str, record_id: str) -> None: ...

    async def reset_legacy_crm_delivery(self) -> int:
        """Null delivery markers written by a different CRM backend.

        Returns the number of qualified leads whose markers were reset;
        see ``python -m src redeliver-crm`` (ADR-010).
        """
        ...

    async def list_recent(
        self, limit: int = 20, status: VerificationStatus | None = None
    ) -> list[LeadSummary]: ...


class DomainAttemptStore(Protocol):
    """Tracks negative outcomes per domain (discovery cooldown)."""

    async def record_attempt(self, domain: str, status: AttemptStatus) -> None: ...

    async def list_cooling_domains(self, cooldown: timedelta, limit: int = 10_000) -> set[str]: ...


class CRMClient(Protocol):
    """Pushes qualified leads (with their outreach draft) to a CRM."""

    async def push(self, lead: VerifiedLead, draft: OutreachDraft | None = None) -> str: ...


class OutreachWriter(Protocol):
    """Drafts a personalized outreach email for a qualified lead."""

    async def draft(self, lead: VerifiedLead) -> OutreachDraft: ...


class LLMCompletionFn(Protocol):
    """Async completion function backed by an OpenAI-compatible API."""

    async def __call__(self, prompt: str) -> str: ...
