"""Platform / chat widget / catalog detectors (pure functions over HTML)."""

from __future__ import annotations

from bs4 import BeautifulSoup

from src.contracts import Platform

SHOPIFY_MARKERS = (
    "cdn.shopify.com",
    "shopify.theme",
    "shopify-features",
    "myshopify.com",
)
WOO_MARKERS = (
    'name="generator" content="woocommerce',
    "wp-content/plugins/woocommerce",
)
CHAT_MARKERS = (
    "intercom",
    "crisp.chat",
    "tawk.to",
    "tidio",
    "livechat",
    "jivosite",
    "zendesk",
)
_PRODUCT_LINK_SELECTORS = 'a[href*="/products/"], a[href*="/product/"]'


def detect_platform(html: str) -> Platform:
    """Detect the e-commerce platform by HTML markers."""
    lowered = html.lower()
    if any(marker in lowered for marker in SHOPIFY_MARKERS):
        return Platform.SHOPIFY
    if any(marker in lowered for marker in WOO_MARKERS):
        return Platform.WOOCOMMERCE
    if "<html" in lowered and html.strip():
        return Platform.CUSTOM
    return Platform.UNKNOWN


def detect_chat_widget(html: str) -> bool:
    """True if a known chat widget marker is present in the HTML."""
    lowered = html.lower()
    return any(marker in lowered for marker in CHAT_MARKERS)


def estimate_catalog_size(soup: BeautifulSoup) -> int | None:
    """Estimate catalog size by unique product links on the page.

    Counts unique hrefs containing '/product' (covers both Shopify
    '/products/' and WooCommerce '/product/'). None = no signals.
    """
    hrefs = {a.get("href") for a in soup.select(_PRODUCT_LINK_SELECTORS)}
    hrefs.discard(None)
    count = len(hrefs)
    return count if count > 0 else None
