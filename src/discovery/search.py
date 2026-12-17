"""Optional DuckDuckGo HTML search used as an extra discovery source."""

from __future__ import annotations

import asyncio
import time
from collections.abc import Sequence
from urllib.parse import parse_qs, urlparse

import httpx
from bs4 import BeautifulSoup
from bs4.element import Tag
from pydantic import ValidationError

from src.contracts import Candidate, DiscoverySource, domain_from_url, utcnow
from src.exceptions import DiscoveryError
from src.logging_conf import get_logger
from src.resilience import RetryPolicy, call_with_retry, is_transient_http_error

SEARCH_URL = "https://html.duckduckgo.com/html/"
_MIN_INTERVAL_SECONDS = 1.0
# Primary DDG HTML anchor class + fallback selector for layout changes.
_RESULT_SELECTORS = ("a.result__a", "a.result__url")
_USER_AGENT = "Mozilla/5.0 (compatible; LeadFlowAI/1.0)"

logger = get_logger(__name__)


def extract_real_url(href: str) -> str | None:
    """Unwrap DuckDuckGo redirect links (``uddg=``) to the target URL."""
    if "uddg=" in href:
        parsed = parse_qs(urlparse(href).query)
        return parsed.get("uddg", [None])[0]
    if href.startswith(("http://", "https://")):
        return href
    return None


def interleave_round_robin(groups: list[list[Candidate]]) -> list[Candidate]:
    """Merge per-query lists by position: q1[0], q2[0], ..., q1[1], q2[1], ...

    Keeps the batch diverse across queries: no single query can fill
    the whole result before the others contribute  .
    """
    merged: list[Candidate] = []
    for position in range(max((len(group) for group in groups), default=0)):
        for group in groups:
            if position < len(group):
                merged.append(group[position])
    return merged


class DuckDuckGoSearch:
    """Fetches candidate URLs from the DuckDuckGo HTML endpoint.

    Runs one request per query (rate-limited between requests) and
    merges the results round-robin. Transient HTTP failures (timeouts,
    429, 5xx) are retried with backoff + full jitter
    (src/resilience.py, ADR-008) before a query gives up.
    """

    def __init__(
        self,
        client: httpx.AsyncClient,
        queries: list[str],
        min_interval_seconds: float = _MIN_INTERVAL_SECONDS,
        retry_policy: RetryPolicy | None = None,
    ) -> None:
        if not queries:
            raise DiscoveryError("DuckDuckGoSearch requires at least one query")
        self._client = client
        self._queries = queries
        self._min_interval = min_interval_seconds
        self._retry_policy = retry_policy if retry_policy is not None else RetryPolicy()
        self._last_request_ts = 0.0

    async def search(self, limit: int) -> list[Candidate]:
        """Return up to ``limit`` unique candidates, round-robin across queries."""
        groups = await self.search_all(per_query_limit=limit)
        candidates: list[Candidate] = []
        seen: set[str] = set()
        for candidate in interleave_round_robin(groups):
            if candidate.domain in seen:
                continue
            seen.add(candidate.domain)
            candidates.append(candidate)
            if len(candidates) >= limit:
                break
        logger.info(
            "search_done",
            extra={
                "queries_total": len(self._queries),
                "queries_ok": len(groups),
                "found": len(candidates),
            },
        )
        return candidates

    async def search_all(self, per_query_limit: int) -> list[list[Candidate]]:
        """Run EVERY query once; return one candidate list per query.

        A failing query is logged and skipped; an empty one is logged
        as a warning (captcha / thin results), so a silently shrinking
        batch is visible in the demo log.
        """
        groups: list[list[Candidate]] = []
        for query in self._queries:
            try:
                found = await self._search_one(query, per_query_limit)
            except DiscoveryError as e:
                # one failing query must not kill the other queries
                logger.warning("search_query_failed", extra={"query": query, "err": str(e)[:200]})
                continue
            if not found:
                logger.warning("search_query_empty", extra={"query": query})
            groups.append(found)
        return groups

    async def _search_one(self, query: str, limit: int) -> list[Candidate]:
        """One search page for one query; raises DiscoveryError on failure."""
        await self._respect_rate_limit()

        async def fetch_page() -> httpx.Response:
            response = await self._client.get(
                SEARCH_URL,
                params={"q": query},
                headers={"User-Agent": _USER_AGENT},
            )
            response.raise_for_status()
            return response

        try:
            response = await call_with_retry(
                fetch_page,
                policy=self._retry_policy,
                retry_on=is_transient_http_error,
                label=f"search:{query[:40]}",
            )
        except (httpx.HTTPError, httpx.InvalidURL) as e:
            # InvalidURL (bad redirect target) is not an HTTPError — see
            # the module docstring; both mean "this query is unusable".
            raise DiscoveryError(f"DuckDuckGo search failed: {type(e).__name__}: {e}") from e

        soup = BeautifulSoup(response.text, "html.parser")
        now = utcnow()
        results: list[Candidate] = []
        anchors: Sequence[Tag] = []
        for selector in _RESULT_SELECTORS:
            found = soup.select(selector)
            if found:
                anchors = found
                break
        for anchor in anchors:
            if len(results) >= limit:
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
                    source_query=query,
                )
            except (ValueError, ValidationError):
                continue
            results.append(candidate)
        return results

    async def _respect_rate_limit(self) -> None:
        """Sleep so that consecutive searches are >= min interval apart."""
        elapsed = time.monotonic() - self._last_request_ts
        if elapsed < self._min_interval:
            await asyncio.sleep(self._min_interval - elapsed)
        self._last_request_ts = time.monotonic()
