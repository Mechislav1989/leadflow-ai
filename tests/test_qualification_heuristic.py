"""HeuristicQualifier tests: deterministic scoring with evidence."""

from __future__ import annotations

from src.contracts import CatalogSizeSource, Platform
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
                has_ecommerce_signals=False,
                fetched_urls=["https://example.com/"],
            )
        )
        assert result.score == 0
        assert result.is_qualified is False
        assert result.evidence == []

    async def test_custom_without_ecommerce_signals_scores_zero_platform(
        self,
    ) -> None:
        qualifier = HeuristicQualifier()
        # a blog/landing on a custom platform: no platform points at all
        result = await qualifier.qualify(
            make_enriched(
                platform=Platform.CUSTOM,
                has_ecommerce_signals=False,
                has_contact_page=False,
                has_chat_widget=False,
                catalog_size=None,
                excerpt="We build handcrafted furniture. Works. Blog.",
            )
        )
        # 0 platform + 5 name + 0 + 0 + 0 + 0 keywords = 5
        assert result.score == 5
        assert result.is_qualified is False

    async def test_custom_with_ecommerce_signals_gets_platform_points(self) -> None:
        qualifier = HeuristicQualifier()
        result = await qualifier.qualify(
            make_enriched(platform=Platform.CUSTOM, has_ecommerce_signals=True)
        )
        # 15 platform + 5 name + 10 contact + 10 chat + 10 catalog + 10 keywords
        assert result.score == 60
        assert result.is_qualified is True
        assert any("E-commerce markers" in e.claim for e in result.evidence)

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

    async def test_evidence_cites_only_fetched_pages(self) -> None:
        qualifier = HeuristicQualifier()
        result = await qualifier.qualify(
            make_enriched(fetched_urls=["https://example.com/", "https://example.com/contact-us"])
        )
        assert result.evidence
        for item in result.evidence:
            assert str(item.source_url) in {
                "https://example.com/",
                "https://example.com/contact-us",
            }

    async def test_contact_evidence_cites_contact_page_not_main(self) -> None:
        qualifier = HeuristicQualifier()
        result = await qualifier.qualify(
            make_enriched(fetched_urls=["https://example.com/", "https://example.com/contact"])
        )
        contact_evidence = [e for e in result.evidence if "Contact page" in e.claim]
        assert contact_evidence, "expected the contact-page evidence item"
        assert str(contact_evidence[0].source_url) == "https://example.com/contact"

    async def test_products_json_catalog_evidence_cites_endpoint(self) -> None:
        qualifier = HeuristicQualifier()
        result = await qualifier.qualify(
            make_enriched(
                catalog_size=77,
                fetched_urls=[
                    "https://example.com/",
                    "https://example.com/products.json?limit=250",
                ],
                catalog_source=CatalogSizeSource.SHOPIFY_PRODUCTS_JSON,
            )
        )
        catalog = [
            e
            for e in result.evidence
            if "/products.json" in e.claim or "catalog size" in e.claim.lower()
        ]
        assert catalog, "expected a catalog evidence item"
        endpoint_evidence = [e for e in result.evidence if "/products.json" in str(e.source_url)]
        assert endpoint_evidence, "expected an evidence item citing the products.json endpoint"

    async def test_contact_email_adds_points_and_evidence(self) -> None:
        qualifier = HeuristicQualifier()
        with_email = await qualifier.qualify(make_enriched(contact_email="info@shop.com"))
        without_email = await qualifier.qualify(make_enriched())
        assert with_email.score == without_email.score + 5
        assert any("contact e-mail" in e.claim.lower() for e in with_email.evidence)

    async def test_missing_information_is_short(self) -> None:
        # > 3 items would trigger a soft verification rule
        qualifier = HeuristicQualifier()
        result = await qualifier.qualify(make_enriched())
        assert 0 < len(result.missing_information) <= 3
