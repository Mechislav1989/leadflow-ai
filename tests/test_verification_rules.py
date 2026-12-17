"""Verification tests: every rule plus the service status assignment."""

from __future__ import annotations

from src.contracts import (
    EvidenceItem,
    LeadQualification,
    Platform,
    VerificationStatus,
)
from src.verification.rules import (
    HARD_RULES,
    SOFT_RULES,
    rule_evidence_excerpt_in_corpus,
    rule_evidence_present,
    rule_evidence_source_fetched,
    rule_low_score_high_confidence,
    rule_name_present,
    rule_score_range,
    rule_store_signals_present,
    rule_too_much_missing_info,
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

    def test_score_range_fires_on_150(self) -> None:
        q = _no_validation_qualification(score=150)
        assert "Score" in (rule_score_range(make_enriched(), q) or "")

    def test_score_range_ok(self) -> None:
        assert rule_score_range(make_enriched(), make_qualification()) is None


class TestStoreSignalsRule:
    def test_qualified_shopify_passes(self) -> None:
        assert rule_store_signals_present(make_enriched(), make_qualification()) is None

    def test_qualified_custom_with_ecom_signals_passes(self) -> None:
        company = make_enriched(platform=Platform.CUSTOM, has_ecommerce_signals=True)
        assert rule_store_signals_present(company, make_qualification()) is None

    def test_qualified_catalog_without_signals_passes(self) -> None:
        company = make_enriched(
            platform=Platform.CUSTOM, has_ecommerce_signals=False, catalog_size=5
        )
        assert rule_store_signals_present(company, make_qualification()) is None

    def test_qualified_blog_is_rejected(self) -> None:
        """The LLM cannot qualify a blog into a store (ADR-003)."""
        company = make_enriched(
            platform=Platform.CUSTOM,
            has_ecommerce_signals=False,
            catalog_size=None,
        )
        message = rule_store_signals_present(company, make_qualification())
        assert message is not None and "no store signals" in message

    def test_not_qualified_blog_is_not_rejected_by_this_rule(self) -> None:
        company = make_enriched(
            platform=Platform.CUSTOM, has_ecommerce_signals=False, catalog_size=None
        )
        q = make_qualification(is_qualified=False)
        assert rule_store_signals_present(company, q) is None

    def test_rule_is_hard(self) -> None:
        assert rule_store_signals_present in HARD_RULES


class TestEvidenceSourceFetchedRule:
    def test_ok(self) -> None:
        # default make_enriched fetched_urls includes https://example.com/
        assert rule_evidence_source_fetched(make_enriched(), make_qualification()) is None

    def test_flags_invented_page(self) -> None:
        q = make_qualification(evidence_urls=["https://example.com/pricing"])
        message = rule_evidence_source_fetched(make_enriched(), q)
        assert message is not None and "never fetched" in message

    def test_ignores_query_string(self) -> None:
        company = make_enriched(
            fetched_urls=["https://example.com/", "https://example.com/products.json?limit=250"]
        )
        q = make_qualification(
            evidence_urls=["https://example.com/products.json", "https://example.com/"]
        )
        assert rule_evidence_source_fetched(company, q) is None

    def test_www_and_scheme_differences_match(self) -> None:
        """https://www.example.com/about == http://example.com/about."""
        company = make_enriched(fetched_urls=["https://www.example.com/about"])
        q = make_qualification(evidence_urls=["http://example.com/about"])
        assert rule_evidence_source_fetched(company, q) is None

    def test_requires_fetched_pages(self) -> None:
        company = make_enriched(fetched_urls=[])
        q = make_qualification(evidence_urls=["https://example.com/"])
        assert rule_evidence_source_fetched(company, q) is not None

    def test_rule_is_soft(self) -> None:
        """A benign URL mismatch must not destroy the lead (ADR-003)."""
        assert rule_evidence_source_fetched in SOFT_RULES


class TestSoftRules:
    def test_low_score_high_confidence_fires(self) -> None:
        q = make_qualification(is_qualified=True, score=40)
        assert rule_low_score_high_confidence(make_enriched(), q) is not None

    def test_too_much_missing_info_fires(self) -> None:
        q = make_qualification(missing=["a", "b", "c", "d"])
        assert rule_too_much_missing_info(make_enriched(), q) is not None

    def test_excerpt_in_corpus_ok_for_real_quote(self) -> None:
        q = make_qualification(
            evidence_urls=["https://example.com/"],
        ).model_copy(
            update={
                "evidence": [
                    EvidenceItem(
                        claim="sells online",
                        source_url="https://example.com/",
                        excerpt="Add to cart",
                    )
                ]
            }
        )
        assert rule_evidence_excerpt_in_corpus(make_enriched(), q) is None

    def test_excerpt_in_corpus_fires_for_fabricated_quote(self) -> None:
        q = make_qualification(
            evidence_urls=["https://example.com/"],
        ).model_copy(
            update={
                "evidence": [
                    EvidenceItem(
                        claim="fabricated",
                        source_url="https://example.com/",
                        excerpt="We are a Fortune 500 enterprise",
                    )
                ]
            }
        )
        message = rule_evidence_excerpt_in_corpus(make_enriched(), q)
        assert message is not None and "not found" in message

    def test_excerpt_none_skips_corpus_check(self) -> None:
        assert rule_evidence_excerpt_in_corpus(make_enriched(), make_qualification()) is None

    def test_all_soft_rules_clean(self) -> None:
        q = make_qualification(score=80, missing=["a"])
        company = make_enriched()
        assert rule_low_score_high_confidence(company, q) is None
        assert rule_too_much_missing_info(company, q) is None
        assert rule_evidence_excerpt_in_corpus(company, q) is None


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

    async def test_unfetched_evidence_source_needs_review(self) -> None:
        """Soft since ADR-003 update: URL mismatch is suspicious, not fraud-proof."""
        verifier = VerifierImpl(FakeRepo())
        q = make_qualification(evidence_urls=["https://elsewhere.com/page"])
        lead = await verifier.verify(make_enriched(), q)
        assert lead.status is VerificationStatus.NEEDS_REVIEW
        assert any("never fetched" in r for r in lead.rejection_reasons)

    async def test_qualified_blog_without_store_signals_rejected(self) -> None:
        verifier = VerifierImpl(FakeRepo())
        company = make_enriched(
            platform=Platform.CUSTOM, has_ecommerce_signals=False, catalog_size=None
        )
        lead = await verifier.verify(company, make_qualification())
        assert lead.status is VerificationStatus.REJECTED
        assert any("no store signals" in r for r in lead.rejection_reasons)

    async def test_fabricated_excerpt_needs_review(self) -> None:
        verifier = VerifierImpl(FakeRepo())
        q = make_qualification(
            evidence_urls=["https://example.com/"],
        ).model_copy(
            update={
                "evidence": [
                    EvidenceItem(
                        claim="fabricated",
                        source_url="https://example.com/",
                        excerpt="We run 50 physical stores",
                    )
                ]
            }
        )
        lead = await verifier.verify(make_enriched(), q)
        assert lead.status is VerificationStatus.NEEDS_REVIEW
        assert any("not found" in r for r in lead.rejection_reasons)

    async def test_duplicate_domain_rejects(self) -> None:
        repo = FakeRepo(existing_domains={"example.com"})
        verifier = VerifierImpl(repo)
        lead = await verifier.verify(make_enriched(), make_qualification())
        assert lead.status is VerificationStatus.REJECTED
        assert any("Duplicate" in r for r in lead.rejection_reasons)
