"""Deterministic heuristic qualifier (offline demo provider, ADR-004).

Scoring model (documented in docs/contracts.md and ADR-004):
- platform: shopify/woocommerce +35, custom +15, unknown +0
- name present +5, contact page +10, chat widget (manual ops) +10
- catalog: >= 50 SKUs +20, >= 10 SKUs +10
- e-commerce keywords in text (uk/pl/en) +10
- fetch errors: -5 each, capped at -15

is_qualified requires score >= 50 AND at least one evidence item;
evidence is built from real detected signals (never invented).
"""

from __future__ import annotations

from src.contracts import (
    CatalogSizeSource,
    EnrichedCompany,
    EvidenceItem,
    LeadQualification,
    Platform,
)
from src.logging_conf import get_logger

logger = get_logger(__name__)

_PLATFORM_SCORE = {
    Platform.SHOPIFY: 35,
    Platform.WOOCOMMERCE: 35,
    Platform.CUSTOM: 15,
    Platform.UNKNOWN: 0,
}
_ECOM_KEYWORDS = (
    "замовлен",  # uk
    "доставка",  # uk
    "кошик",  # uk
    "koszyk",  # pl
    "zamów",  # pl
    "dostawa",  # pl
    "cart",  # en
    "checkout",  # en
    "shipping",  # en
)
_FETCH_ERROR_PENALTY = 5
_FETCH_ERROR_PENALTY_CAP = 15


def _find_excerpt(text: str, keyword: str, window: int = 80) -> str | None:
    """Return a short text window around the first keyword occurrence."""
    idx = text.lower().find(keyword)
    if idx == -1:
        return None
    start = max(0, idx - window // 2)
    return text[start : start + window].strip()


def _main_url(company: EnrichedCompany) -> str:
    """Main page URL (first fetched page, always present)."""
    return str(company.fetched_urls[0]) if company.fetched_urls else str(company.candidate.url)


def _contact_url(company: EnrichedCompany) -> str:
    """URL of the contact page among the fetched pages."""
    for url in company.fetched_urls:
        if "/contact" in str(url):
            return str(url)
    return _main_url(company)


class HeuristicQualifier:
    """Deterministic fallback qualifier: same Protocol as the LLM one."""

    async def qualify(self, company: EnrichedCompany) -> LeadQualification:
        """Score a company from its enrichment signals."""
        evidence: list[EvidenceItem] = []
        reasons: list[str] = []
        main_url = _main_url(company)

        platform_score = _PLATFORM_SCORE[company.platform]
        if company.platform is Platform.CUSTOM and not company.has_ecommerce_signals:
            # HTML site without cart/checkout/buy markers: a blog or a
            # landing page, not an online store — no platform points.
            platform_score = 0
        score = platform_score

        if platform_score > 0 and company.platform in (
            Platform.SHOPIFY,
            Platform.WOOCOMMERCE,
        ):
            reasons.append(f"Store runs on {company.platform.value}")
            evidence.append(
                EvidenceItem(
                    claim=f"Platform marker for {company.platform.value} found in page source",
                    source_url=main_url,
                    excerpt=None,
                )
            )
        elif platform_score > 0 and company.platform is Platform.CUSTOM:
            reasons.append("Custom store with e-commerce signals (cart/checkout)")
            evidence.append(
                EvidenceItem(
                    claim="E-commerce markers (cart/checkout) found in page source",
                    source_url=main_url,
                    excerpt=None,
                )
            )

        if company.name:
            score += 5
        if company.has_contact_page:
            score += 10
            reasons.append("Public contact page is available")
            evidence.append(
                EvidenceItem(
                    claim="Contact page returned HTTP 200",
                    source_url=_contact_url(company),
                    excerpt=None,
                )
            )
        if company.contact_email:
            score += 5
            reasons.append("Public business contact e-mail is published")
            evidence.append(
                EvidenceItem(
                    claim=f"Public role-based contact e-mail ({company.contact_email}) "
                    "published on the site",
                    source_url=_contact_url(company),
                    excerpt=None,
                )
            )
        if company.has_chat_widget:
            score += 10
            reasons.append("Chat widget detected (sign of manual customer ops)")
            evidence.append(
                EvidenceItem(
                    claim="Chat widget script found in page source",
                    source_url=main_url,
                    excerpt=None,
                )
            )
        if company.estimated_catalog_size is not None:
            if company.estimated_catalog_size >= 50:
                score += 20
            elif company.estimated_catalog_size >= 10:
                score += 10
            if company.catalog_size_source is CatalogSizeSource.SHOPIFY_PRODUCTS_JSON:
                catalog_url = next(
                    (str(u) for u in company.fetched_urls if "/products.json" in str(u)),
                    main_url,
                )
                evidence.append(
                    EvidenceItem(
                        claim=(
                            "Public /products.json endpoint lists "
                            f"{company.estimated_catalog_size} products"
                        ),
                        source_url=catalog_url,
                        excerpt=None,
                    )
                )
            else:
                evidence.append(
                    EvidenceItem(
                        claim=f"Estimated catalog size: {company.estimated_catalog_size} products",
                        source_url=main_url,
                        excerpt=None,
                    )
                )
            reasons.append(f"~{company.estimated_catalog_size} products in the catalog")

        keyword = next(
            (k for k in _ECOM_KEYWORDS if _find_excerpt(company.raw_text_excerpt, k)), None
        )
        if keyword is not None:
            score += 10
            reasons.append("E-commerce activity keywords found in page text")
            evidence.append(
                EvidenceItem(
                    claim=f"Keyword '{keyword}' found on the homepage",
                    source_url=main_url,
                    excerpt=_find_excerpt(company.raw_text_excerpt, keyword),
                )
            )

        score -= min(len(company.fetch_errors) * _FETCH_ERROR_PENALTY, _FETCH_ERROR_PENALTY_CAP)
        score = max(0, min(100, score))
        is_qualified = score >= 50 and bool(evidence)

        logger.info(
            "qualification_heuristic",
            extra={
                "domain": company.candidate.domain,
                "score": score,
                "is_qualified": is_qualified,
            },
        )
        return LeadQualification(
            is_qualified=is_qualified,
            score=score,
            reasons=reasons,
            evidence=evidence,
            missing_information=[
                "employee count is not public",
                "current automation stack is unknown",
            ],
        )
