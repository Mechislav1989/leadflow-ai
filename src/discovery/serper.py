from __future__ import annotations

from typing import Any

import httpx
from pydantic import ValidationError

from src.contracts import Candidate, DiscoverySource, domain_from_url, utcnow
from src.discovery.search import interleave_round_robin
from src.exceptions import DiscoveryError
from src.logging_conf import get_logger
from src.resilience import RetryPolicy, call_with_retry, is_transient_http_error

_SEARCH_PATH = "/search"
#: Serper's "num" parameter accepts 10..100; one page per query is enough
_MAX_PER_QUERY = 30

logger = get_logger(__name__)


class SerperSearch:
    """WebSearchProvider backed by the serper.dev Google SERP API."""

    def __init__(
        self,
        client: httpx.AsyncClient,
        api_key: str,
        queries: list[str],
        base_url: str = "https://google.serper.dev",
        retry_policy: RetryPolicy | None = None,
    ) -> None:
        if not api_key:
            raise DiscoveryError("SerperSearch requires an API key")
        if not queries:
            raise DiscoveryError("SerperSearch requires at least one query")
        self._client = client
        self._api_key = api_key
        self._queries = queries
        self._search_url = base_url.rstrip("/") + _SEARCH_PATH
        self._retry_policy = retry_policy if retry_policy is not None else RetryPolicy()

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
                "provider": "serper",
                "queries_total": len(self._queries),
                "queries_ok": len(groups),
                "found": len(candidates),
            },
        )
        return candidates

    async def search_all(self, per_query_limit: int) -> list[list[Candidate]]:
        """Run EVERY query once; return one candidate list per query.

        A failing query is logged and skipped; an empty one is logged
        as a warning, so a silently shrinking batch stays visible.
        """
        groups: list[list[Candidate]] = []
        for query in self._queries:
            try:
                found = await self._search_one(query, per_query_limit)
            except DiscoveryError as e:
                logger.warning("search_query_failed", extra={"query": query, "err": str(e)[:200]})
                continue
            if not found:
                logger.warning("search_query_empty", extra={"query": query})
            groups.append(found)
        return groups

    async def _search_one(self, query: str, limit: int) -> list[Candidate]:
        """One API call for one query; raises DiscoveryError on failure."""
        num = max(1, min(limit, _MAX_PER_QUERY))

        async def request() -> httpx.Response:
            response = await self._client.post(
                self._search_url,
                headers={"X-API-KEY": self._api_key},
                json={"q": query, "num": num},
            )
            response.raise_for_status()
            return response

        try:
            response = await call_with_retry(
                request,
                policy=self._retry_policy,
                retry_on=is_transient_http_error,
                label=f"serper:{query[:40]}",
            )
        except (httpx.HTTPError, httpx.InvalidURL) as e:
            raise DiscoveryError(f"Serper search failed: {type(e).__name__}: {e}") from e

        try:
            data: Any = response.json()
        except ValueError as e:
            raise DiscoveryError(f"Serper returned non-JSON body: {e}") from e
        organic = data.get("organic") if isinstance(data, dict) else None
        if not isinstance(organic, list):
            return []

        now = utcnow()
        results: list[Candidate] = []
        for entry in organic:
            if len(results) >= limit:
                break
            link = entry.get("link") if isinstance(entry, dict) else None
            if not isinstance(link, str) or not link.startswith(("http://", "https://")):
                continue
            try:
                candidate = Candidate(
                    url=link,
                    domain=domain_from_url(link),
                    discovered_via=DiscoverySource.SEARCH,
                    discovered_at=now,
                    source_query=query,
                )
            except (ValueError, ValidationError):
                continue
            results.append(candidate)
        return results
