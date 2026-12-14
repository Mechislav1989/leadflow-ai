"""Verification rules: pure functions, no I/O (duplicate check lives in service)."""

from __future__ import annotations

from collections.abc import Callable
from urllib.parse import urlsplit

from src.contracts import EnrichedCompany, LeadQualification

CheckResult = str | None  # None = passed, str = violation message
Rule = Callable[[EnrichedCompany, LeadQualification], CheckResult]


def _normalized(text: str) -> str:
    """Whitespace-squeezed, case-insensitive text for containment checks."""
    return " ".join(text.split()).casefold()


def _url_key(url: str) -> str:
    """scheme://host/path (query string ignored) for URL comparison."""
    parts = urlsplit(url)
    return f"{parts.scheme}://{parts.netloc}{parts.path}".rstrip("/")


def rule_name_present(company: EnrichedCompany, q: LeadQualification) -> CheckResult:
    """Company name must be resolved."""
    if not company.name or not company.name.strip():
        return "Company name is empty"
    return None


def rule_evidence_present(company: EnrichedCompany, q: LeadQualification) -> CheckResult:
    """A qualified lead must cite evidence."""
    if q.is_qualified and not q.evidence:
        return "is_qualified=True but no evidence provided"
    return None


def rule_score_range(company: EnrichedCompany, q: LeadQualification) -> CheckResult:
    """Score must fit 0..100."""
    if not 0 <= q.score <= 100:
        return f"Score out of range: {q.score}"
    return None


def rule_evidence_source_fetched(company: EnrichedCompany, q: LeadQualification) -> CheckResult:
    """Every evidence URL must be a page that was actually downloaded."""
    fetched = {_url_key(str(url)) for url in company.fetched_urls}
    if not fetched:
        return "No pages were fetched for this candidate"
    for item in q.evidence:
        if _url_key(str(item.source_url)) not in fetched:
            return f"Evidence cites a page that was never fetched: {item.source_url}"
    return None


# --- soft rules: lead survives, but flagged for human review ---


def rule_low_score_high_confidence(company: EnrichedCompany, q: LeadQualification) -> CheckResult:
    """Qualified but weak score is suspicious."""
    if q.is_qualified and q.score < 50:
        return f"Qualified but low score ({q.score})"
    return None


def rule_too_much_missing_info(company: EnrichedCompany, q: LeadQualification) -> CheckResult:
    """Too many unknowns make the qualification unreliable."""
    if len(q.missing_information) > 3:
        return f"Too much missing info: {len(q.missing_information)} items"
    return None


def rule_evidence_excerpt_in_corpus(company: EnrichedCompany, q: LeadQualification) -> CheckResult:
    """An evidence excerpt must appear verbatim in the fetched text."""
    corpus = _normalized(company.raw_text_excerpt)
    for item in q.evidence:
        if item.excerpt is None:
            continue
        if _normalized(item.excerpt) not in corpus:
            return f"Evidence excerpt not found in fetched text: {item.excerpt[:60]!r}"
    return None


HARD_RULES: list[Rule] = [
    rule_name_present,
    rule_evidence_present,
    rule_score_range,
    rule_evidence_source_fetched,
]

SOFT_RULES: list[Rule] = [
    rule_low_score_high_confidence,
    rule_too_much_missing_info,
    rule_evidence_excerpt_in_corpus,
]
