"""BeautifulSoup helpers: extract name and clean text excerpt."""

from __future__ import annotations

from bs4 import BeautifulSoup

_STRIP_TAGS = ("nav", "footer", "script", "style", "noscript", "header")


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


def extract_text_excerpt(html: str, max_chars: int = 2000) -> str:
    """Visible text without nav/footer/scripts, whitespace-squeezed, truncated."""
    soup = _make_soup(html)
    for tag in soup.find_all(_STRIP_TAGS):
        tag.decompose()
    text = " ".join(soup.get_text(" ").split())
    return text[:max_chars]
