"""Optional DuckDuckGo HTML search used as an extra discovery source."""

from __future__ import annotations

import asyncio
import time
from urllib.parse import parse_qs, urlparse

import httpx
from bs4 import BeautifulSoup
from pydantic import ValidationError

from src.contracts import Candidate, DiscoverySource, domain_from_url, utcnow
from src.exceptions import DiscoveryError
from src.logging_conf import get_logger

SEARCH_URL = "https://html.duckduckgo.com/html/"
_MIN_INTERVAL_SECONDS = 1.0

logger = get_logger(__name__)


def extract_real_url(href: str) -> str | None:
    """Unwrap DuckDuckGo redirect links (``uddg=``) to the target URL."""
    if "uddg=" in href:
        parsed = parse_qs(urlparse(href).query)
        return parsed.get("uddg", [None])[0]
    if href.startswith(("http://", "https://")):
        return href
    return None


class DuckDuckGoSearch:
    """Fetches candidate URLs from the DuckDuckGo HTML endpoint.

    One request per call, rate-limited to one request per interval.
    """

    def __init__(
        self,
        client: httpx.AsyncClient,
        query: str,
        min_interval_seconds: float = _MIN_INTERVAL_SECONDS,
    ) -> None:
        self._client = client
        self._query = query
        self._min_interval = min_interval_seconds
        self._last_request_ts = 0.0

    async def search(self, limit: int) -> list[Candidate]:
        """Return up to ``limit`` unique candidates from one search page."""
        await self._respect_rate_limit()
        try:
            response = await self._client.get(
                SEARCH_URL,
                params={"q": self._query},
                headers={"User-Agent": "Mozilla/5.0 (compatible; LeadFlowAI/1.0)"},
            )
            response.raise_for_status()
        except httpx.HTTPError as e:
            raise DiscoveryError(f"DuckDuckGo search failed: {e}") from e

        soup = BeautifulSoup(response.text, "html.parser")
        now = utcnow()
        candidates: list[Candidate] = []
        seen: set[str] = set()
        for anchor in soup.select("a.result__a"):
            if len(candidates) >= limit:
                break
            raw_href = anchor.get("href")
            if not isinstance(raw_href, str):
                continue
            url = extract_real_url(raw_href)
            if url is None:
                continue
            try:
                candidate = Candidate(
                    url=url,
                    domain=domain_from_url(url),
                    discovered_via=DiscoverySource.SEARCH,
                    discovered_at=now,
                )
            except (ValueError, ValidationError):
                continue
            if candidate.domain in seen:
                continue
            seen.add(candidate.domain)
            candidates.append(candidate)

        logger.info("search_done", extra={"query": self._query, "found": len(candidates)})
        return candidates

    async def _respect_rate_limit(self) -> None:
        """Sleep so that consecutive searches are >= min interval apart."""
        elapsed = time.monotonic() - self._last_request_ts
        if elapsed < self._min_interval:
            await asyncio.sleep(self._min_interval - elapsed)
        self._last_request_ts = time.monotonic()
