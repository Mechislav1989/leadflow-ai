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
# DOM selectors proving the page actually sells something: a cart or
# checkout form/link, or an add-to-cart button. Text-level markers
# (uk/pl/en) are checked against the VISIBLE text, not the raw HTML, so
# a "buy" string inside a random class name no longer fakes a store.
_ECOM_DOM_SELECTORS = (
    "form[action*='cart']",
    "form[action*='checkout']",
    "a[href*='/cart']",
    "a[href*='/checkout']",
    "a[href*='/product']",
    "button[class*='add-to-cart']",
    "a[class*='add-to-cart']",
    "form[class*='add-to-cart']",
)
_ECOM_TEXT_MARKERS = (
    "add to cart",
    "add-to-cart",
    "buy now",
    "shop now",
    "do koszyka",
    "kup teraz",
    "замовити",
    "додати в кошик",
    "купити",
)
#: JSON-LD structured data: a Product / Offer / AggregateOffer node is
#: the strongest machine-readable proof of an online store. Whitespace
#: is stripped before matching, so compact and pretty JSON both work.
_JSONLD_STORE_TYPES = ('"@type":"product"', '"@type":"offer"', '"@type":"aggregateoffer"')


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


def detect_ecommerce_signals(html: str) -> bool:
    """True if the page shows signs of actually selling online.

    DOM-based  : cart/checkout forms and links, add-to-cart
    controls, product JSON-LD structured data, or commerce wording in
    the VISIBLE page text (uk/pl/en). Distinguishes custom stores from
    blogs / landing pages without matching random substrings in the
    raw HTML source.
    """
    soup = BeautifulSoup(html, "html.parser")
    for selector in _ECOM_DOM_SELECTORS:
        if soup.select(selector):
            return True
    for script in soup.select('script[type="application/ld+json"]'):
        content = "".join(script.get_text().split()).lower()
        if any(marker in content for marker in _JSONLD_STORE_TYPES):
            return True
    text = " ".join(soup.get_text(" ").split()).lower()
    return any(marker in text for marker in _ECOM_TEXT_MARKERS)


def estimate_catalog_size(soup: BeautifulSoup) -> int | None:
    """Estimate catalog size by unique product links on the page.

    Counts unique hrefs containing '/product' (covers both Shopify
    '/products/' and WooCommerce '/product/'). None = no signals.
    """
    hrefs = {a.get("href") for a in soup.select(_PRODUCT_LINK_SELECTORS)}
    hrefs.discard(None)
    count = len(hrefs)
    return count if count > 0 else None
