"""BeautifulSoup helpers: extract name and clean text excerpt."""

from __future__ import annotations

import re
from urllib.parse import urlsplit

from bs4 import BeautifulSoup

_STRIP_TAGS = ("nav", "footer", "script", "style", "noscript", "header")

#: Substrings of a link PATH that mark a contact page. Shopify keeps them
#: under /pages/contact, WooCommerce under /kontakt (PL) — the anchor
#: href is the single source of truth, we only need the keywords
#: (en "contact", pl "kontakt", uk "контакт").
_CONTACT_HREF_MARKERS = ("contact", "kontakt", "контакт")
#: Same idea for the about page (en "about", pl "o nas", uk "про нас").
_ABOUT_HREF_MARKERS = ("about", "o-nas", "onas", "pro-nas", "pro_nas", "про-нас", "про_нас")
#: Role-based local parts: a public business inbox (info@, hello@, ...).
#: A personal address (firstname@) is a privacy non-goal and is skipped
#: unless nothing better was published.
_GENERIC_LOCAL_PARTS = (
    "info",
    "hello",
    "contact",
    "sales",
    "office",
    "shop",
    "store",
    "support",
    "team",
    "hi",
    "mail",
    "help",
    "orders",
    "zamowienia",
    "kontakt",
)
_EMAIL_RE = re.compile(r"^[a-z0-9][a-z0-9._%+-]*@[a-z0-9.-]+\.[a-z]{2,}$")


def _make_soup(html: str) -> BeautifulSoup:
    return BeautifulSoup(html, "html.parser")


def extract_name(html: str) -> str | None:
    """Site name: ``og:site_name`` → ``<title>`` → ``<h1>`` → None.

    ``og:site_name`` wins over ``<title>``: SEO titles are usually long
    keyword strings, while site_name is the clean brand name.
    """
    soup = _make_soup(html)
    og = soup.find("meta", attrs={"property": "og:site_name"})
    og_content = og.get("content") if og is not None else None
    if isinstance(og_content, str) and og_content.strip():
        return og_content.strip()[:200]
    if soup.title and soup.title.get_text(strip=True):
        return soup.title.get_text(strip=True)[:200]
    h1 = soup.find("h1")
    if h1 and h1.get_text(strip=True):
        return h1.get_text(strip=True)[:200]
    return None


def _find_page_link(html: str, markers: tuple[str, ...]) -> str | None:
    """Href of the first anchor whose PATH contains one of the markers.

    Looks at the link PATH (not the anchor text), so an icon-only footer
    link still counts. Returns the raw href (relative or absolute);
    ``mailto:``/``tel:``/``javascript:`` and same-page ``#`` anchors are
    ignored. None when no matching link exists.
    """
    soup = _make_soup(html)
    for anchor in soup.find_all("a"):
        href = anchor.get("href")
        if not isinstance(href, str) or not href.strip():
            continue
        if href.startswith(("mailto:", "tel:", "javascript:", "#")):
            continue
        path = urlsplit(href).path.lower()
        if any(marker in path for marker in markers):
            return href.strip()
    return None


def find_contact_link(html: str) -> str | None:
    """Href of the contact page anchor (contact / kontakt / «контакт»)."""
    return _find_page_link(html, _CONTACT_HREF_MARKERS)


def find_about_link(html: str) -> str | None:
    """Href of the about page anchor (about / o-nas / «про нас»)."""
    return _find_page_link(html, _ABOUT_HREF_MARKERS)


def extract_public_email(*pages: str) -> str | None:
    """Best public business e-mail from ``mailto:`` links of the given pages.

    Pages are checked in order (contact page first, homepage second);
    a role-based address (info@, hello@, sales@, ...) beats any other
    mailbox, personal-looking addresses are a fallback of last resort.
    Obvious tracking parameters (``?subject=``) are stripped.
    """
    fallback: str | None = None
    for html in pages:
        if not html:
            continue
        soup = _make_soup(html)
        for anchor in soup.find_all("a", href=True):
            href = anchor.get("href")
            if not isinstance(href, str) or not href.lower().startswith("mailto:"):
                continue
            address = href[len("mailto:") :].split("?")[0].strip().lower()
            if not _EMAIL_RE.match(address):
                continue
            local_part = address.split("@", 1)[0]
            if local_part in _GENERIC_LOCAL_PARTS:
                return address
            if fallback is None:
                fallback = address
    return fallback


def extract_text_excerpt(html: str, max_chars: int = 2000) -> str:
    """Visible text without nav/footer/scripts, whitespace-squeezed, truncated."""
    soup = _make_soup(html)
    for tag in soup.find_all(_STRIP_TAGS):
        tag.decompose()
    text = " ".join(soup.get_text(" ").split())
    return text[:max_chars]
