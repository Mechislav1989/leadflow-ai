"""Enrichment tests: platform detection, parsing, robots, size cap,
products.json catalog, error handling (respx)."""

from __future__ import annotations

import json
from types import ModuleType
from typing import Any

import httpx
import pytest
import respx
from src.contracts import CatalogSizeSource, Platform
from src.enrichment.detectors import (
    detect_chat_widget,
    detect_ecommerce_signals,
    detect_platform,
)
from src.enrichment.parsers import extract_name, extract_text_excerpt
from src.enrichment.service import EnricherImpl
from src.exceptions import EnrichmentError
from src.resilience import RetryPolicy

from tests.conftest import make_candidate, read_fixture

ROBOTS_DISALLOW_ALL = "User-agent: *\nDisallow: /\n"
ROBOTS_DISALLOW_CONTACT = "User-agent: *\nDisallow: /contact\n"
ROBOTS_ALLOW_ALL = "User-agent: *\nDisallow:\n"


def make_enricher(http_client: httpx.AsyncClient, **kwargs: Any) -> EnricherImpl:
    """Enricher with zero-wait retries for fast tests."""
    defaults: dict[str, Any] = {"retry_policy": RetryPolicy(initial_wait=0.0, max_wait=0.0)}
    defaults.update(kwargs)
    return EnricherImpl(http_client, **defaults)


def mock_site(respx_mock: ModuleType, host: str, pages: dict[str, int | str]) -> None:
    """Register respx routes for a host: {path: status or html}.

    Exact routes are registered first; any other path on the host
    returns 404 (respx requires every request to be mocked).
    """
    for path, payload in pages.items():
        route = respx_mock.get(url=f"https://{host}{path}")
        if isinstance(payload, int):
            route.mock(return_value=httpx.Response(payload))
        else:
            route.mock(return_value=httpx.Response(200, text=payload))
    respx_mock.get(url__startswith=f"https://{host}/").mock(return_value=httpx.Response(404))


class TestDetectors:
    def test_shopify(self, shopify_html: str) -> None:
        assert detect_platform(shopify_html) is Platform.SHOPIFY

    def test_woocommerce(self, woocommerce_html: str) -> None:
        assert detect_platform(woocommerce_html) is Platform.WOOCOMMERCE

    def test_custom(self) -> None:
        assert detect_platform("<html><body>hello</body></html>") is Platform.CUSTOM

    def test_unknown_for_empty(self) -> None:
        assert detect_platform("") is Platform.UNKNOWN

    def test_chat_widget_detected(self, shopify_html: str) -> None:
        assert detect_chat_widget(shopify_html) is True

    def test_chat_widget_absent(self) -> None:
        assert detect_chat_widget("<html><body>hi</body></html>") is False

    def test_ecommerce_signals_present(self, shopify_html: str) -> None:
        # fixture has /products/ links and "Замовлення"
        assert detect_ecommerce_signals(shopify_html) is True

    def test_ecommerce_signals_absent_for_landing(self) -> None:
        # custom.html fixture: a studio portfolio site, no cart/buy markers
        assert detect_ecommerce_signals(read_fixture("custom.html")) is False


class TestParsers:
    def test_name_prefers_og_site_name_over_seo_title(self, shopify_html: str) -> None:
        # og:site_name ("TestShop") is cleaner than the SEO title
        assert extract_name(shopify_html) == "TestShop"

    def test_name_falls_back_to_title(self) -> None:
        html = "<html><head><title>SEO Title</title></head><body><h1>Brand</h1></body></html>"
        assert extract_name(html) == "SEO Title"

    def test_name_from_h1(self) -> None:
        assert extract_name("<html><body><h1>From H1</h1></body></html>") == "From H1"

    def test_name_from_og_site_name(self) -> None:
        html = '<html><head><meta property="og:site_name" content="OG Name"></head></html>'
        assert extract_name(html) == "OG Name"

    def test_name_none(self) -> None:
        assert extract_name("<html><body>no name</body></html>") is None

    def test_excerpt_strips_noise(self, shopify_html: str) -> None:
        excerpt = extract_text_excerpt(shopify_html)
        assert "FOOTER_SCRIPT_JUNK" not in excerpt
        assert "STYLEJUNK" not in excerpt
        assert "Каталог" not in excerpt  # nav removed
        assert "Доставка по Україні" in excerpt


class TestEnricher:
    @respx.mock
    async def test_shopify_site(self, http_client: httpx.AsyncClient, shopify_html: str) -> None:
        mock_site(
            respx,
            "example.com",
            {
                "/": shopify_html,
                "/about": "<html><body>about page</body></html>",
                "/contact": "<html><body>contact page</body></html>",
                "/products.json?limit=250": 404,
            },
        )
        company = await make_enricher(http_client).enrich(make_candidate())
        assert company.platform is Platform.SHOPIFY
        assert company.name is not None and "TestShop" in company.name
        assert company.has_contact_page is True
        assert company.has_chat_widget is True
        assert company.estimated_catalog_size == 3
        assert company.catalog_size_source is CatalogSizeSource.HOMEPAGE_LINKS
        assert company.has_ecommerce_signals is True
        assert company.fetch_errors == []
        # fetched_urls: main + about + contact actually downloaded
        fetched = [str(url) for url in company.fetched_urls]
        assert "https://example.com/" in fetched
        assert "https://example.com/about" in fetched
        assert "https://example.com/contact" in fetched

    @respx.mock
    async def test_shopify_catalog_from_products_json(
        self, http_client: httpx.AsyncClient, shopify_html: str
    ) -> None:
        products = {"products": [{"id": i} for i in range(77)]}
        mock_site(
            respx,
            "example.com",
            {
                "/": shopify_html,
                "/about": 404,
                "/contact": 404,
                "/products.json?limit=250": json.dumps(products),
            },
        )
        company = await make_enricher(http_client).enrich(make_candidate())
        assert company.estimated_catalog_size == 77
        assert company.catalog_size_source is CatalogSizeSource.SHOPIFY_PRODUCTS_JSON
        assert any("/products.json" in str(url) for url in company.fetched_urls)

    @respx.mock
    async def test_products_json_error_falls_back_to_links(
        self, http_client: httpx.AsyncClient, shopify_html: str
    ) -> None:
        mock_site(
            respx,
            "example.com",
            {
                "/": shopify_html,
                "/about": 404,
                "/contact": 404,
                "/products.json?limit=250": "not json at all",
            },
        )
        company = await make_enricher(http_client).enrich(make_candidate())
        assert company.estimated_catalog_size == 3
        assert company.catalog_size_source is CatalogSizeSource.HOMEPAGE_LINKS

    @respx.mock
    async def test_woocommerce_site(
        self, http_client: httpx.AsyncClient, woocommerce_html: str
    ) -> None:
        mock_site(
            respx,
            "example.com",
            {"/": woocommerce_html, "/about": 404, "/contact": "ok"},
        )
        company = await make_enricher(http_client).enrich(make_candidate())
        assert company.platform is Platform.WOOCOMMERCE
        assert company.has_chat_widget is True  # tawk.to marker

    @respx.mock
    async def test_custom_site_without_ecommerce_signals(
        self, http_client: httpx.AsyncClient
    ) -> None:
        custom = read_fixture("custom.html")
        mock_site(respx, "example.com", {"/": custom})
        company = await make_enricher(http_client).enrich(make_candidate())
        assert company.platform is Platform.CUSTOM
        assert company.has_chat_widget is False
        assert company.has_contact_page is False
        assert company.estimated_catalog_size is None
        assert company.has_ecommerce_signals is False

    @respx.mock
    async def test_custom_site_with_ecommerce_signals(self, http_client: httpx.AsyncClient) -> None:
        custom = read_fixture("custom.html").replace(
            "Contact us by email.", 'Buy now — <a href="/checkout">checkout</a>'
        )
        mock_site(respx, "example.com", {"/": custom})
        company = await make_enricher(http_client).enrich(make_candidate())
        assert company.platform is Platform.CUSTOM
        assert company.has_ecommerce_signals is True

    @respx.mock
    async def test_empty_html(self, http_client: httpx.AsyncClient) -> None:
        mock_site(respx, "example.com", {"/": ""})
        company = await make_enricher(http_client).enrich(make_candidate())
        assert company.platform is Platform.UNKNOWN
        assert company.name is None

    @respx.mock
    async def test_main_page_404_raises(self, http_client: httpx.AsyncClient) -> None:
        mock_site(respx, "example.com", {"/": 404})
        with pytest.raises(EnrichmentError):
            await make_enricher(http_client).enrich(make_candidate())

    @respx.mock
    async def test_main_page_timeout_raises(self, http_client: httpx.AsyncClient) -> None:
        route = respx.get("https://example.com/")
        route.mock(side_effect=httpx.ConnectTimeout("boom"))
        with pytest.raises(EnrichmentError):
            await make_enricher(http_client).enrich(make_candidate())

    @respx.mock
    async def test_subpage_404_recorded_not_fatal(
        self, http_client: httpx.AsyncClient, shopify_html: str
    ) -> None:
        mock_site(
            respx,
            "example.com",
            {"/": shopify_html, "/about": 404, "/contact": "<html>ok</html>"},
        )
        company = await make_enricher(http_client).enrich(make_candidate())
        assert company.fetch_errors and "/about" in company.fetch_errors[0]
        assert company.has_contact_page is True

    @respx.mock
    async def test_contact_fallback_path(
        self, http_client: httpx.AsyncClient, shopify_html: str
    ) -> None:
        mock_site(
            respx,
            "example.com",
            {
                "/": shopify_html,
                "/about": "<html>ok</html>",
                "/contact": 404,
                "/contact-us": "<html>ok</html>",
            },
        )
        company = await make_enricher(http_client).enrich(make_candidate())
        assert company.has_contact_page is True
        assert "https://example.com/contact-us" in [str(u) for u in company.fetched_urls]
        assert company.fetch_errors == []

    @respx.mock
    async def test_contact_missing_both_paths(
        self, http_client: httpx.AsyncClient, shopify_html: str
    ) -> None:
        mock_site(
            respx,
            "example.com",
            {"/": shopify_html, "/about": 404, "/contact": 404},
        )
        company = await make_enricher(http_client).enrich(make_candidate())
        assert company.has_contact_page is False
        assert any("contact" in err for err in company.fetch_errors)

    @respx.mock
    async def test_transient_500_retried(
        self, http_client: httpx.AsyncClient, shopify_html: str
    ) -> None:
        route = respx.get("https://example.com/")
        route.side_effect = [
            httpx.Response(500),
            httpx.Response(200, text=shopify_html),
        ]
        mock_site(respx, "example.com", {"/about": 404, "/contact": 404})
        company = await make_enricher(http_client).enrich(make_candidate())
        assert route.call_count == 2
        assert company.platform is Platform.SHOPIFY

    @respx.mock
    async def test_persistent_503_exhausts_retries(self, http_client: httpx.AsyncClient) -> None:
        # three transient failures in a row -> all attempts spent
        route = respx.get("https://example.com/").mock(return_value=httpx.Response(503))
        mock_site(respx, "example.com", {"/about": 404, "/contact": 404})
        with pytest.raises(EnrichmentError):
            await make_enricher(http_client).enrich(make_candidate())
        assert route.call_count == 3

    @respx.mock
    async def test_429_rate_limit_retried(
        self, http_client: httpx.AsyncClient, shopify_html: str
    ) -> None:
        # 429 is transient: one throttled response, then the real page
        route = respx.get("https://example.com/")
        route.side_effect = [
            httpx.Response(429),
            httpx.Response(200, text=shopify_html),
        ]
        mock_site(respx, "example.com", {"/about": 404, "/contact": 404})
        company = await make_enricher(http_client).enrich(make_candidate())
        assert route.call_count == 2
        assert company.platform is Platform.SHOPIFY


class TestRobotsCompliance:
    @respx.mock
    async def test_robots_disallow_all_blocks_enrichment(
        self, http_client: httpx.AsyncClient, shopify_html: str
    ) -> None:
        mock_site(
            respx,
            "example.com",
            {"/": shopify_html, "/robots.txt": ROBOTS_DISALLOW_ALL},
        )
        with pytest.raises(EnrichmentError, match="robots"):
            await make_enricher(http_client).enrich(make_candidate())

    @respx.mock
    async def test_robots_disallow_contact_is_soft(
        self, http_client: httpx.AsyncClient, shopify_html: str
    ) -> None:
        mock_site(
            respx,
            "example.com",
            {"/": shopify_html, "/robots.txt": ROBOTS_DISALLOW_CONTACT},
        )
        company = await make_enricher(http_client).enrich(make_candidate())
        assert company.has_contact_page is False
        assert any("robots" in err for err in company.fetch_errors)

    @respx.mock
    async def test_robots_server_error_allows(
        self, http_client: httpx.AsyncClient, shopify_html: str
    ) -> None:
        mock_site(
            respx,
            "example.com",
            {"/": shopify_html, "/robots.txt": 503},
        )
        company = await make_enricher(http_client).enrich(make_candidate())
        assert company.platform is Platform.SHOPIFY

    @respx.mock
    async def test_robots_missing_404_allows(
        self, http_client: httpx.AsyncClient, shopify_html: str
    ) -> None:
        mock_site(
            respx,
            "example.com",
            {"/": shopify_html, "/about": 404, "/contact": 404},
        )
        company = await make_enricher(http_client).enrich(make_candidate())
        assert company.platform is Platform.SHOPIFY

    @respx.mock
    async def test_robots_parser_is_cached_per_domain(
        self, http_client: httpx.AsyncClient, shopify_html: str
    ) -> None:
        robots_route = respx.get("https://example.com/robots.txt").mock(
            return_value=httpx.Response(200, text=ROBOTS_ALLOW_ALL)
        )
        mock_site(
            respx,
            "example.com",
            {"/": shopify_html, "/about": 404, "/contact": "<html>ok</html>"},
        )
        enricher = make_enricher(http_client)
        await enricher.enrich(make_candidate())
        await enricher.enrich(make_candidate())
        assert robots_route.call_count == 1  # cached after the first fetch


class TestResponseSizeCap:
    @respx.mock
    async def test_streaming_cap_truncates_body(self, http_client: httpx.AsyncClient) -> None:
        huge = "<html><body>" + ("A" * 50_000) + "</body></html>"
        mock_site(respx, "example.com", {"/": huge, "/about": 404, "/contact": 404})
        company = await make_enricher(http_client, max_bytes=1000).enrich(make_candidate())
        # the visible text is capped, not the whole 50k page
        assert len(company.raw_text_excerpt) <= 1000
        assert "A" * 100 in company.raw_text_excerpt
