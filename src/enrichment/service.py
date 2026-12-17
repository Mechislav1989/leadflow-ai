"""Enrichment service: fetch public pages and build EnrichedCompany."""

from __future__ import annotations

import asyncio
import json
from dataclasses import dataclass
from typing import Any
from urllib.parse import urljoin

import httpx
from bs4 import BeautifulSoup

from src.contracts import (
    Candidate,
    CatalogSizeSource,
    EnrichedCompany,
    Platform,
    utcnow,
)
from src.enrichment.detectors import (
    detect_chat_widget,
    detect_ecommerce_signals,
    detect_platform,
    estimate_catalog_size,
)
from src.enrichment.parsers import (
    extract_name,
    extract_public_email,
    extract_text_excerpt,
    find_about_link,
    find_contact_link,
)
from src.enrichment.robots import RobotGuard
from src.exceptions import EnrichmentError
from src.logging_conf import get_logger
from src.resilience import RetryPolicy, call_with_retry, is_transient_http_error

logger = get_logger(__name__)

_SHOPIFY_PRODUCTS_LIMIT = 250  # one products.json page; result is a lower bound
#: Shopify's product key in /products.json — counted in truncated
#: payloads as a reliable LOWER bound of the catalog size.
_SHOPIFY_HANDLE_KEY = '"handle"'


def _path_of(url: str) -> str:
    """Short path label like '/about' for logs and fetch_errors."""
    marker = url.find("//")
    slash = url.find("/", marker + 2) if marker != -1 else -1
    return url[slash:] if slash != -1 else "/"


@dataclass(frozen=True)
class _FetchedPage:
    """Body of one fetched page plus whether the byte cap cut it short."""

    text: str
    truncated: bool


@dataclass(frozen=True)
class _PageFetch:
    """Result of an optional page fetch (html on success, error note otherwise)."""

    html: str | None
    error: str | None
    robots_blocked: bool = False


@dataclass(frozen=True)
class _LinkedPageFetch:
    """Result of the about/contact probing: the URL that worked, or why none did."""

    url: str | None
    html: str | None
    error: str | None


class EnricherImpl:
    """Enricher implementation: main + about + contact pages.

    The about and contact pages are located via the homepage anchors
    first (contact / kontakt / "контакт" and about / o-nas / "про нас"
    in the link href — Shopify keeps them under ``/pages/contact`` and
    ``/pages/about``), then via the well-known paths. A single injected
    httpx client is reused. Sub-page failures land in fetch_errors; a
    main page failure raises EnrichmentError. robots.txt is checked per
    origin before fetching. Transient HTTP failures are retried with
    backoff + full jitter (src/resilience.py, ADR-008).
    """

    def __init__(
        self,
        client: httpx.AsyncClient,
        robots: RobotGuard | None = None,
        concurrency: int = 3,
        max_bytes: int = 2_000_000,
        retry_policy: RetryPolicy | None = None,
    ) -> None:
        self._client = client
        self._robots = robots if robots is not None else RobotGuard(client)
        self._semaphore = asyncio.Semaphore(concurrency)
        self._max_bytes = max_bytes
        self._retry_policy = retry_policy if retry_policy is not None else RetryPolicy()

    async def enrich(self, candidate: Candidate) -> EnrichedCompany:
        """Fetch public signals for one candidate."""
        logger.info("enrich_start", extra={"domain": candidate.domain})
        base_url = str(candidate.url)

        if not await self._robots.allows(base_url):
            raise EnrichmentError(f"robots.txt disallows {base_url}")

        main_html = (await self._fetch_required(base_url)).text
        fetched_urls: list[str] = [base_url]

        about_fetch, contact_fetch = await asyncio.gather(
            self._fetch_about(base_url, main_html),
            self._fetch_contact(base_url, main_html),
        )
        if about_fetch.url is not None:
            fetched_urls.append(about_fetch.url)
        if contact_fetch.url is not None:
            fetched_urls.append(contact_fetch.url)
        fetch_errors = [err for err in (about_fetch.error, contact_fetch.error) if err is not None]

        name = extract_name(main_html)
        if name is None and about_fetch.html is not None:
            name = extract_name(about_fetch.html)

        excerpts = [extract_text_excerpt(main_html)]
        if about_fetch.html is not None:
            excerpts.append(extract_text_excerpt(about_fetch.html))
        excerpt = " ".join(part for part in excerpts if part)[:2000]

        platform = detect_platform(main_html)
        main_soup = BeautifulSoup(main_html, "html.parser")
        catalog_size, catalog_source = await self._catalog_size(base_url, platform, main_soup)
        if catalog_source is CatalogSizeSource.SHOPIFY_PRODUCTS_JSON:
            fetched_urls.append(
                urljoin(base_url, f"/products.json?limit={_SHOPIFY_PRODUCTS_LIMIT}")
            )

        contact_email = extract_public_email(contact_fetch.html or "", main_html)

        company = EnrichedCompany(
            candidate=candidate,
            name=name,
            platform=platform,
            has_contact_page=contact_fetch.url is not None,
            contact_email=contact_email,
            has_chat_widget=detect_chat_widget(main_html),
            estimated_catalog_size=catalog_size,
            catalog_size_source=catalog_source,
            has_ecommerce_signals=detect_ecommerce_signals(main_html),
            fetched_urls=fetched_urls,
            raw_text_excerpt=excerpt,
            fetched_at=utcnow(),
            fetch_errors=fetch_errors,
        )
        logger.info(
            "enrich_ok",
            extra={
                "domain": candidate.domain,
                "platform": company.platform.value,
                "name_len": len(company.name or ""),
                "catalog_source": catalog_source.value if catalog_source else None,
                "has_contact_page": company.has_contact_page,
                "has_email": contact_email is not None,
                "fetch_errors": len(company.fetch_errors),
            },
        )
        return company

    async def _catalog_size(
        self, base_url: str, platform: Platform, main_soup: BeautifulSoup
    ) -> tuple[int | None, CatalogSizeSource | None]:
        """Real catalog size for Shopify (products.json), links otherwise."""
        if platform is Platform.SHOPIFY:
            size = await self._shopify_catalog_size(base_url)
            if size is not None:
                return size, CatalogSizeSource.SHOPIFY_PRODUCTS_JSON
        links = estimate_catalog_size(main_soup)
        if links is None:
            return None, None
        return links, CatalogSizeSource.HOMEPAGE_LINKS

    async def _shopify_catalog_size(self, base_url: str) -> int | None:
        """Count products via the public /products.json endpoint.

        Returns None on any failure (robots, HTTP, parsing) so the
        caller falls back to homepage link counting. A payload truncated
        by the byte cap cannot be JSON-parsed — its product ``handle``
        keys are counted instead, a reliable LOWER bound of the catalog.
        """
        url = urljoin(base_url, f"/products.json?limit={_SHOPIFY_PRODUCTS_LIMIT}")
        try:
            if not await self._robots.allows(url):
                return None
            page = await self._fetch_with_retry(url)
        except EnrichmentError as e:
            logger.info(
                "products_json_unavailable",
                extra={"url": url, "err": type(e).__name__},
            )
            return None
        try:
            data: Any = json.loads(page.text)
        except ValueError:
            if page.truncated:
                handles = page.text.count(_SHOPIFY_HANDLE_KEY)
                if handles > 0:
                    logger.info(
                        "products_json_truncated",
                        extra={"url": url, "handles": handles},
                    )
                    return handles
            return None
        products = data.get("products") if isinstance(data, dict) else None
        if not isinstance(products, list):
            return None
        return len(products)

    async def _fetch_about(self, base_url: str, main_html: str) -> _LinkedPageFetch:
        """Locate the about page: homepage anchor first, then ``/about``."""
        candidates: list[str] = []
        anchor_href = find_about_link(main_html)
        if anchor_href is not None:
            anchor_url = urljoin(base_url, anchor_href)
            if anchor_url.startswith(("http://", "https://")):
                candidates.append(anchor_url)
        if urljoin(base_url, "/about") not in candidates:
            candidates.append(urljoin(base_url, "/about"))
        return await self._probe_first(candidates, label="about page")

    async def _fetch_contact(self, base_url: str, main_html: str) -> _LinkedPageFetch:
        """Locate the contact page: homepage anchors first, then known paths.

        The anchor link found on the homepage is the most specific hint
        (Shopify: ``/pages/contact``; PL: ``/kontakt``), so it is probed
        first; the well-known paths follow. Probing stops at the first
        page that returns HTTP 200. A robots-blocked path is reported
        immediately — a site that disallows crawling keeps its verdict.
        """
        candidates: list[str] = []
        anchor_href = find_contact_link(main_html)
        if anchor_href is not None:
            anchor_url = urljoin(base_url, anchor_href)
            if anchor_url.startswith(("http://", "https://")):
                candidates.append(anchor_url)
        for path in ("/contact", "/contact-us", "/pages/contact"):
            url = urljoin(base_url, path)
            if url not in candidates:
                candidates.append(url)
        return await self._probe_first(candidates, label="contact page")

    async def _probe_first(self, candidates: list[str], *, label: str) -> _LinkedPageFetch:
        """Probe candidate URLs in order; first HTTP 200 wins."""
        tried = [_path_of(url) for url in candidates]
        for url in candidates:
            fetch = await self._fetch_page_soft(url)
            if fetch.html is not None:
                return _LinkedPageFetch(url=url, html=fetch.html, error=None)
            if fetch.robots_blocked:
                # robots.txt blocks the path: report the real reason,
                # do not probe further paths of a disallowing site.
                return _LinkedPageFetch(url=None, html=None, error=fetch.error)
        return _LinkedPageFetch(
            url=None,
            html=None,
            error=f"{label} not found (tried {', '.join(tried)})",
        )

    async def _fetch_page_soft(self, url: str) -> _PageFetch:
        """Fetch an optional page, honouring robots; never raises."""
        if not await self._robots.allows(url):
            return _PageFetch(
                html=None,
                error=f"robots.txt disallows {_path_of(url)}",
                robots_blocked=True,
            )
        try:
            page = await self._fetch_with_retry(url)
        except EnrichmentError as e:
            return _PageFetch(html=None, error=f"GET {_path_of(url)}: {e}")
        return _PageFetch(html=page.text, error=None)

    async def _fetch_required(self, url: str) -> _FetchedPage:
        """Fetch the main page or raise EnrichmentError."""
        try:
            return await self._fetch_with_retry(url)
        except EnrichmentError as e:
            logger.error("enrich_main_failed", extra={"url": url, "err": str(e)[:200]})
            raise

    async def _fetch_with_retry(self, url: str) -> _FetchedPage:
        """GET one URL; retry transient errors with backoff+jitter; cap size."""
        try:
            return await call_with_retry(
                lambda: self._fetch_once(url),
                policy=self._retry_policy,
                retry_on=is_transient_http_error,
                label=f"GET {_path_of(url)}",
            )
        except (httpx.HTTPError, httpx.InvalidURL) as e:
            # InvalidURL (malformed redirect target) is NOT an HTTPError
            # subclass — it must surface as a domain error, not crash
            # the run through asyncio.gather.
            raise EnrichmentError(f"failed to fetch {url}: {type(e).__name__}") from e

    async def _fetch_once(self, url: str) -> _FetchedPage:
        """Single streamed HTTP GET, hard-capped at max_bytes.

        The body is read chunk by chunk and the connection is closed as
        soon as the cap is reached, so an oversized page never gets
        fully downloaded. A declared-but-unknown charset falls back to
        UTF-8 (``bytes.decode`` raises LookupError for bad codec names).
        """
        async with self._semaphore:
            chunks: list[bytes] = []
            received = 0
            truncated = False
            async with self._client.stream("GET", url) as response:
                response.raise_for_status()
                charset = response.charset_encoding or "utf-8"
                async for chunk in response.aiter_bytes():
                    if received + len(chunk) > self._max_bytes:
                        take = self._max_bytes - received
                        if take > 0:
                            chunks.append(chunk[:take])
                        truncated = True
                        break
                    chunks.append(chunk)
                    received += len(chunk)
        if truncated:
            logger.warning("page_truncated", extra={"url": url, "bytes": self._max_bytes})
        return _FetchedPage(text=_decode(b"".join(chunks), charset), truncated=truncated)


def _decode(data: bytes, charset: str) -> str:
    """Decode with the declared charset; unknown codec names -> UTF-8."""
    try:
        return data.decode(charset, errors="ignore")
    except LookupError:
        logger.warning("unknown_charset_fallback_utf8", extra={"charset": charset})
        return data.decode("utf-8", errors="ignore")
