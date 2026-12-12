"""Domain contracts: Pydantic models and service interfaces.

Single source of truth: docs/contracts.md. Keep them in sync.
"""

from __future__ import annotations

from datetime import UTC, datetime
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


class DiscoverySource(StrEnum):
    """How a candidate URL was found."""

    SEED = "seed"
    SEARCH = "search"


class VerificationStatus(StrEnum):
    """Outcome of the verification layer."""

    PASSED = "passed"
    NEEDS_REVIEW = "needs_review"
    REJECTED = "rejected"


class Candidate(BaseModel):
    """Discovery result: a URL before enrichment.

    Invariant: ``domain`` must equal the normalized host of ``url``.
    Use :func:`domain_from_url` when constructing a Candidate.
    """

    model_config = ConfigDict(frozen=True)

    url: HttpUrl
    domain: Domain
    discovered_via: DiscoverySource
    discovered_at: datetime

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
    has_chat_widget: bool = False
    estimated_catalog_size: int | None = Field(default=None, ge=0)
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
    """A lead after the verification layer has checked the qualification."""

    model_config = ConfigDict(frozen=True)

    company: EnrichedCompany
    qualification: LeadQualification
    status: VerificationStatus
    rejection_reasons: list[str] = Field(default_factory=list)
    verified_at: datetime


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
    """Finds candidate URLs."""

    async def discover(self, limit: int) -> list[Candidate]: ...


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

    async def list_recent(
        self, limit: int = 20, status: VerificationStatus | None = None
    ) -> list[LeadSummary]: ...


class CRMClient(Protocol):
    """Pushes qualified leads to a CRM (Airtable or local fallback)."""

    async def push(self, lead: VerifiedLead) -> str: ...


class LLMCompletionFn(Protocol):
    """Async completion function backed by an OpenAI-compatible API."""

    async def __call__(self, prompt: str) -> str: ...
