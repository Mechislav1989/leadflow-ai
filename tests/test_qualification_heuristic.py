"""HeuristicQualifier tests: deterministic scoring with evidence."""

from __future__ import annotations

from src.contracts import Platform
from src.qualification.heuristic import HeuristicQualifier

from tests.conftest import make_enriched


class TestHeuristicQualifier:
    async def test_full_shopify_profile_qualifies(self) -> None:
        qualifier = HeuristicQualifier()
        result = await qualifier.qualify(
            make_enriched(
                platform=Platform.SHOPIFY,
                catalog_size=60,  # +20
                has_chat_widget=True,
                has_contact_page=True,
            )
        )
        # 35 platform + 5 name + 10 contact + 10 chat + 20 catalog + 10 keywords
        assert result.score == 90
        assert result.is_qualified is True
        assert result.evidence, "qualified heuristic result must carry evidence"

    async def test_small_catalog_scores_lower(self) -> None:
        qualifier = HeuristicQualifier()
        small = await qualifier.qualify(make_enriched(platform=Platform.SHOPIFY, catalog_size=12))
        # 35 + 5 + 10 + 10 + 10 (catalog) + 10 (keywords) = 80
        assert small.score == 80

    async def test_empty_site_not_qualified(self) -> None:
        qualifier = HeuristicQualifier()
        result = await qualifier.qualify(
            make_enriched(
                name=None,
                platform=Platform.UNKNOWN,
                has_contact_page=False,
                has_chat_widget=False,
                catalog_size=None,
                excerpt="",
            )
        )
        assert result.score == 0
        assert result.is_qualified is False
        assert result.evidence == []

    async def test_fetch_errors_reduce_score(self) -> None:
        qualifier = HeuristicQualifier()
        result = await qualifier.qualify(
            make_enriched(platform=Platform.SHOPIFY, fetch_errors=["a", "b"])
        )
        # 80 - 2*5 = 70
        assert result.score == 70

    async def test_score_always_in_range(self) -> None:
        qualifier = HeuristicQualifier()
        result = await qualifier.qualify(
            make_enriched(platform=Platform.WOOCOMMERCE, catalog_size=500)
        )
        assert 0 <= result.score <= 100

    async def test_evidence_cites_company_url(self) -> None:
        qualifier = HeuristicQualifier()
        result = await qualifier.qualify(make_enriched())
        assert result.evidence
        for item in result.evidence:
            assert str(item.source_url).startswith("https://example.com")

    async def test_missing_information_is_short(self) -> None:
        # > 3 items would trigger a soft verification rule
        qualifier = HeuristicQualifier()
        result = await qualifier.qualify(make_enriched())
        assert 0 < len(result.missing_information) <= 3
