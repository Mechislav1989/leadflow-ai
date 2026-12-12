"""Enrichment service: fetch public pages and build EnrichedCompany."""

from __future__ import annotations

import asyncio
from urllib.parse import urljoin

import httpx
from bs4 import BeautifulSoup
from tenacity import (
    AsyncRetrying,
    retry_if_exception,
    stop_after_attempt,
    wait_exponential,
)

from src.contracts import Candidate, EnrichedCompany, utcnow
from src.enrichment.detectors import detect_chat_widget, detect_platform, estimate_catalog_size
from src.enrichment.parsers import extract_name, extract_text_excerpt
from src.exceptions import EnrichmentError
from src.logging_conf import get_logger

logger = get_logger(__name__)


def _is_transient(exc: BaseException) -> bool:
    """Retry only on timeouts, transport errors, HTTP 429 and 5xx."""
    if isinstance(exc, (httpx.TimeoutException, httpx.TransportError)):
        return True
    if isinstance(exc, httpx.HTTPStatusError):
        status = exc.response.status_code
        return status == 429 or status >= 500
    return False


def _path_of(url: str) -> str:
    """Short path label like '/about' for logs and fetch_errors."""
    marker = url.find("//")
    slash = url.find("/", marker + 2) if marker != -1 else -1
    return url[slash:] if slash != -1 else "/"


class EnricherImpl:
    """Enricher implementation: main + /about + /contact pages.

    A single injected httpx client is reused. Sub-page failures land in
    fetch_errors; a main page failure raises EnrichmentError.
    """

    def __init__(
        self,
        client: httpx.AsyncClient,
        concurrency: int = 3,
        max_bytes: int = 2_000_000,
        retry_attempts: int = 3,
        retry_wait_min: float = 1.0,
        retry_wait_max: float = 10.0,
    ) -> None:
        self._client = client
        self._semaphore = asyncio.Semaphore(concurrency)
        self._max_bytes = max_bytes
        self._retry_attempts = retry_attempts
        self._retry_wait_min = retry_wait_min
        self._retry_wait_max = retry_wait_max

    async def enrich(self, candidate: Candidate) -> EnrichedCompany:
        """Fetch public signals for one candidate."""
        logger.info("enrich_start", extra={"domain": candidate.domain})
        base_url = str(candidate.url)

        main_html = await self._fetch_required(base_url)
        (about_html, about_err), (contact_ok, contact_err) = await asyncio.gather(
            self._fetch_soft(urljoin(base_url, "/about")),
            self._fetch_contact(base_url),
        )
        fetch_errors = [err for err in (about_err, contact_err) if err is not None]

        name = extract_name(main_html)
        if name is None and about_html is not None:
            name = extract_name(about_html)

        excerpts = [extract_text_excerpt(main_html)]
        if about_html is not None:
            excerpts.append(extract_text_excerpt(about_html))
        excerpt = " ".join(part for part in excerpts if part)[:2000]

        main_soup = BeautifulSoup(main_html, "html.parser")
        company = EnrichedCompany(
            candidate=candidate,
            name=name,
            platform=detect_platform(main_html),
            has_contact_page=contact_ok,
            has_chat_widget=detect_chat_widget(main_html),
            estimated_catalog_size=estimate_catalog_size(main_soup),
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
                "fetch_errors": len(company.fetch_errors),
            },
        )
        return company

    async def _fetch_contact(self, base_url: str) -> tuple[bool, str | None]:
        """Try /contact, fall back to /contact-us."""
        html, _ = await self._fetch_soft(urljoin(base_url, "/contact"))
        if html is not None:
            return True, None
        html, _ = await self._fetch_soft(urljoin(base_url, "/contact-us"))
        if html is not None:
            return True, None
        return False, "contact page not found (tried /contact, /contact-us)"

    async def _fetch_soft(self, url: str) -> tuple[str | None, str | None]:
        """Fetch an optional page; return (html, error_message)."""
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
        """GET one URL; retry transient errors; cap response size."""
        try:
            async for attempt in AsyncRetrying(
                stop=stop_after_attempt(self._retry_attempts),
                wait=wait_exponential(
                    multiplier=0.5, min=self._retry_wait_min, max=self._retry_wait_max
                ),
                retry=retry_if_exception(_is_transient),
                reraise=True,
            ):
                with attempt:
                    return await self._fetch_once(url)
        except httpx.HTTPError as e:
            raise EnrichmentError(f"failed to fetch {url}: {type(e).__name__}") from e
        raise AssertionError("unreachable: AsyncRetrying always returns or raises")

    async def _fetch_once(self, url: str) -> str:
        """Single HTTP GET, capped at max_bytes."""
        async with self._semaphore:
            response = await self._client.get(url)
            response.raise_for_status()
            content = response.content
            if len(content) > self._max_bytes:
                logger.warning("page_truncated", extra={"url": url, "bytes": len(content)})
                content = content[: self._max_bytes]
            return content.decode(response.charset_encoding or "utf-8", errors="ignore")
