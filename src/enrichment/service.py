"""Enrichment service: fetch public pages and build EnrichedCompany."""

from __future__ import annotations

import asyncio
import json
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
from src.enrichment.parsers import extract_name, extract_text_excerpt
from src.enrichment.robots import RobotGuard
from src.exceptions import EnrichmentError
from src.logging_conf import get_logger
from src.resilience import RetryPolicy, call_with_retry, is_transient_http_error

logger = get_logger(__name__)

_SHOPIFY_PRODUCTS_LIMIT = 250  # one products.json page; result is a lower bound


def _path_of(url: str) -> str:
    """Short path label like '/about' for logs and fetch_errors."""
    marker = url.find("//")
    slash = url.find("/", marker + 2) if marker != -1 else -1
    return url[slash:] if slash != -1 else "/"


class EnricherImpl:
    """Enricher implementation: main + /about + /contact pages.

    A single injected httpx client is reused. Sub-page failures land in
    fetch_errors; a main page failure raises EnrichmentError. robots.txt
    is checked per origin before fetching. Transient HTTP failures are
    retried with backoff + full jitter (src/resilience.py, ADR-008).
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

        main_html = await self._fetch_required(base_url)
        fetched_urls: list[str] = [base_url]

        (about_html, about_err), (contact_url, contact_err) = await asyncio.gather(
            self._fetch_page_soft(urljoin(base_url, "/about")),
            self._fetch_contact(base_url),
        )
        if about_html is not None:
            about_url = urljoin(base_url, "/about")
            fetched_urls.append(about_url)
        if contact_url is not None:
            fetched_urls.append(contact_url)
        fetch_errors = [err for err in (about_err, contact_err) if err is not None]

        name = extract_name(main_html)
        if name is None and about_html is not None:
            name = extract_name(about_html)

        excerpts = [extract_text_excerpt(main_html)]
        if about_html is not None:
            excerpts.append(extract_text_excerpt(about_html))
        excerpt = " ".join(part for part in excerpts if part)[:2000]

        platform = detect_platform(main_html)
        main_soup = BeautifulSoup(main_html, "html.parser")
        catalog_size, catalog_source = await self._catalog_size(base_url, platform, main_soup)
        if catalog_source is CatalogSizeSource.SHOPIFY_PRODUCTS_JSON:
            fetched_urls.append(
                urljoin(base_url, f"/products.json?limit={_SHOPIFY_PRODUCTS_LIMIT}")
            )

        company = EnrichedCompany(
            candidate=candidate,
            name=name,
            platform=platform,
            has_contact_page=contact_url is not None,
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
        caller falls back to homepage link counting.
        """
        url = urljoin(base_url, f"/products.json?limit={_SHOPIFY_PRODUCTS_LIMIT}")
        try:
            if not await self._robots.allows(url):
                return None
            html = await self._fetch_with_retry(url)
            data: Any = json.loads(html)
            products = data.get("products") if isinstance(data, dict) else None
            if not isinstance(products, list):
                return None
            return len(products)
        except (EnrichmentError, ValueError) as e:
            logger.info(
                "products_json_unavailable",
                extra={"url": url, "err": type(e).__name__},
            )
            return None

    async def _fetch_contact(self, base_url: str) -> tuple[str | None, str | None]:
        """Try /contact, fall back to /contact-us. Returns (url, error)."""
        for path in ("/contact", "/contact-us"):
            url = urljoin(base_url, path)
            html, err = await self._fetch_page_soft(url)
            if html is not None:
                return url, None
            if err is not None and "robots" in err:
                # robots.txt blocks the path: report the real reason
                return None, err
        return None, "contact page not found (tried /contact, /contact-us)"

    async def _fetch_page_soft(self, url: str) -> tuple[str | None, str | None]:
        """Fetch an optional page, honouring robots; return (html, error)."""
        if not await self._robots.allows(url):
            return None, f"robots.txt disallows {_path_of(url)}"
        try:
            return await self._fetch_with_retry(url), None
        except EnrichmentError as e:
            return None, f"GET {_path_of(url)}: {e}"

    async def _fetch_required(self, url: str) -> str:
        """Fetch the main page or raise EnrichmentError."""
        try:
            return await self._fetch_with_retry(url)
        except EnrichmentError as e:
            logger.error("enrich_main_failed", extra={"url": url, "err": str(e)[:200]})
            raise

    async def _fetch_with_retry(self, url: str) -> str:
        """GET one URL; retry transient errors with backoff+jitter; cap size."""
        try:
            return await call_with_retry(
                lambda: self._fetch_once(url),
                policy=self._retry_policy,
                retry_on=is_transient_http_error,
                label=f"GET {_path_of(url)}",
            )
        except httpx.HTTPError as e:
            raise EnrichmentError(f"failed to fetch {url}: {type(e).__name__}") from e

    async def _fetch_once(self, url: str) -> str:
        """Single streamed HTTP GET, hard-capped at max_bytes.

        The body is read chunk by chunk and the connection is closed as
        soon as the cap is reached, so an oversized page never gets
        fully downloaded.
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
            return b"".join(chunks).decode(charset, errors="ignore")
