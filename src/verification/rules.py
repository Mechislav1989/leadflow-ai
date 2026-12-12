"""Verification rules: pure functions, no I/O (duplicate check lives in service)."""

from __future__ import annotations

from collections.abc import Callable

from src.contracts import EnrichedCompany, LeadQualification

CheckResult = str | None  # None = passed, str = violation message
Rule = Callable[[EnrichedCompany, LeadQualification], CheckResult]


def rule_url_valid(company: EnrichedCompany, q: LeadQualification) -> CheckResult:
    """Candidate URL must be present."""
    if not str(company.candidate.url):
        return "URL is empty"
    return None


def rule_domain_present(company: EnrichedCompany, q: LeadQualification) -> CheckResult:
    """Candidate domain must be present."""
    if not company.candidate.domain:
        return "Domain is empty"
    return None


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


def rule_evidence_host(company: EnrichedCompany, q: LeadQualification) -> CheckResult:
    """Every evidence item must have a host in its source URL."""
    for item in q.evidence:
        host = (item.source_url.host or "").lower()
        if not host:
            return f"Evidence has no host: {item.claim}"
    return None


def rule_score_range(company: EnrichedCompany, q: LeadQualification) -> CheckResult:
    """Score must fit 0..100."""
    if not 0 <= q.score <= 100:
        return f"Score out of range: {q.score}"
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


def rule_evidence_foreign_domain(company: EnrichedCompany, q: LeadQualification) -> CheckResult:
    """Evidence citing another domain deserves a human look."""
    company_host = (company.candidate.url.host or "").lower().removeprefix("www.")
    for item in q.evidence:
        host = (item.source_url.host or "").lower().removeprefix("www.")
        if host and host != company_host:
            return f"Evidence cites foreign domain: {host}"
    return None


HARD_RULES: list[Rule] = [
    rule_url_valid,
    rule_domain_present,
    rule_name_present,
    rule_evidence_present,
    rule_evidence_host,
    rule_score_range,
]

SOFT_RULES: list[Rule] = [
    rule_low_score_high_confidence,
    rule_too_much_missing_info,
    rule_evidence_foreign_domain,
]
