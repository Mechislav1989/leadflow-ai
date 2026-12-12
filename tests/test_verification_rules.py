"""Verification tests: every rule plus the service status assignment."""

from __future__ import annotations

from src.contracts import (
    EvidenceItem,
    LeadQualification,
    VerificationStatus,
)
from src.verification.rules import (
    rule_domain_present,
    rule_evidence_foreign_domain,
    rule_evidence_host,
    rule_evidence_present,
    rule_low_score_high_confidence,
    rule_name_present,
    rule_score_range,
    rule_too_much_missing_info,
    rule_url_valid,
)
from src.verification.service import VerifierImpl

from tests.conftest import FakeRepo, make_enriched, make_qualification


def _no_validation_qualification(**kwargs: object) -> LeadQualification:
    """Build a LeadQualification bypassing pydantic (rules are defense-in-depth)."""
    base = {
        "is_qualified": True,
        "score": 80,
        "reasons": ["r"],
        "evidence": [EvidenceItem(claim="c", source_url="https://example.com/", excerpt=None)],
        "missing_information": ["x"],
    }
    base.update(kwargs)
    return LeadQualification.model_construct(**base)  # type: ignore[arg-type]


class TestHardRules:
    def test_url_valid_ok(self) -> None:
        assert rule_url_valid(make_enriched(), make_qualification()) is None

    def test_domain_present_ok(self) -> None:
        assert rule_domain_present(make_enriched(), make_qualification()) is None

    def test_name_present_fires(self) -> None:
        company = make_enriched(name=None)
        assert "name" in (rule_name_present(company, make_qualification()) or "")

    def test_evidence_present_fires_when_qualified(self) -> None:
        q = make_qualification(is_qualified=True).model_copy(update={"evidence": []})
        message = rule_evidence_present(make_enriched(), q)
        assert message is not None and "evidence" in message

    def test_evidence_present_ok_when_not_qualified(self) -> None:
        q = make_qualification(is_qualified=False, evidence_urls=[])
        assert rule_evidence_present(make_enriched(), q) is None

    def test_evidence_host_ok(self) -> None:
        assert rule_evidence_host(make_enriched(), make_qualification()) is None

    def test_score_range_fires_on_150(self) -> None:
        q = _no_validation_qualification(score=150)
        assert "Score" in (rule_score_range(make_enriched(), q) or "")

    def test_score_range_ok(self) -> None:
        assert rule_score_range(make_enriched(), make_qualification()) is None


class TestSoftRules:
    def test_low_score_high_confidence_fires(self) -> None:
        q = make_qualification(is_qualified=True, score=40)
        assert rule_low_score_high_confidence(make_enriched(), q) is not None

    def test_too_much_missing_info_fires(self) -> None:
        q = make_qualification(missing=["a", "b", "c", "d"])
        assert rule_too_much_missing_info(make_enriched(), q) is not None

    def test_evidence_foreign_domain_fires(self) -> None:
        q = make_qualification(evidence_urls=["https://other-site.com/x"])
        assert rule_evidence_foreign_domain(make_enriched(), q) is not None

    def test_all_soft_rules_clean(self) -> None:
        q = make_qualification(score=80, missing=["a"])
        company = make_enriched()
        assert rule_low_score_high_confidence(company, q) is None
        assert rule_too_much_missing_info(company, q) is None
        assert rule_evidence_foreign_domain(company, q) is None


class TestVerifierService:
    async def test_clean_lead_passes(self) -> None:
        verifier = VerifierImpl(FakeRepo())
        lead = await verifier.verify(make_enriched(), make_qualification())
        assert lead.status is VerificationStatus.PASSED
        assert lead.rejection_reasons == []

    async def test_hard_violation_rejects(self) -> None:
        verifier = VerifierImpl(FakeRepo())
        lead = await verifier.verify(make_enriched(name=None), make_qualification())
        assert lead.status is VerificationStatus.REJECTED
        assert lead.rejection_reasons

    async def test_soft_violation_needs_review(self) -> None:
        verifier = VerifierImpl(FakeRepo())
        q = make_qualification(evidence_urls=["https://elsewhere.com/page"])
        lead = await verifier.verify(make_enriched(), q)
        assert lead.status is VerificationStatus.NEEDS_REVIEW
        assert any("foreign" in r for r in lead.rejection_reasons)

    async def test_duplicate_domain_rejects(self) -> None:
        repo = FakeRepo(existing_domains={"example.com"})
        verifier = VerifierImpl(repo)
        lead = await verifier.verify(make_enriched(), make_qualification())
        assert lead.status is VerificationStatus.REJECTED
        assert any("Duplicate" in r for r in lead.rejection_reasons)
