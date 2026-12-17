"""SeedDiscovery: combines the seed file and an optional search provider."""

from __future__ import annotations

from src.contracts import Candidate, WebSearchProvider
from src.discovery.seeds import load_seeds
from src.exceptions import DiscoveryError
from src.logging_conf import get_logger

logger = get_logger(__name__)

#: Over-fetch factor: search is asked for limit x HEADROOM unique
#: candidates so that filtering out known / cooling domains still
#: leaves a full ``limit`` batch of NEW candidates.
_SEARCH_HEADROOM = 3
#: Hard cap for the search pool (one DDG page holds ~30 results).
_MAX_SEARCH_POOL = 90


class MultiSourceDiscovery:
    """DiscoveryProvider implementation.

    Combines search results (primary) with the seed file (optional
    bootstrap). A missing/empty seed file is a warning, not an error —
    only a fully empty result raises.
    """

    def __init__(self, seeds_path: str, search: WebSearchProvider | None = None) -> None:
        self._seeds_path = seeds_path
        self._search = search

    async def discover(
        self, limit: int, *, exclude_domains: set[str] | None = None
    ) -> list[Candidate]:
        """Return up to ``limit`` new candidates (domain-deduplicated).

        ``exclude_domains`` (stored leads + cooling domains) is applied
        BEFORE the cut to ``limit``.
        """
        exclude = exclude_domains or set()
        picked: list[Candidate] = []
        seen: set[str] = set()
        raw_found = 0  # candidates the sources offered BEFORE exclusion

        def take(candidate: Candidate) -> bool:
            """Dedup + exclusion gate for every source; True when taken."""
            if candidate.domain in seen or candidate.domain in exclude:
                return False
            seen.add(candidate.domain)
            picked.append(candidate)
            return True

        # --- primary source: multi-query search, over-fetched on purpose
        search_dropped = 0
        if self._search is not None:
            pool_target = min(limit * _SEARCH_HEADROOM, _MAX_SEARCH_POOL)
            try:
                found = await self._search.search(pool_target)
            except DiscoveryError as e:
                logger.warning("search_failed", extra={"err": str(e)})
                found = []
            raw_found += len(found)
            if not found:
                # server IP -> captcha/empty DDG page; seeds carry the run
                logger.warning("search_no_results", extra={"pool_target": pool_target})
            for candidate in found:
                if candidate.domain in exclude:
                    search_dropped += 1
                    continue
                if take(candidate) and len(picked) >= limit:
                    break

        # --- fallback source: seeds fill the remainder (never shadow search)
        if len(picked) < limit:
            try:
                seeds = load_seeds(self._seeds_path)
            except DiscoveryError as e:
                if not picked and not raw_found:
                    raise DiscoveryError(
                        "no candidates: search returned nothing and the seed "
                        f"file is unusable ({e})"
                    ) from e
                logger.warning("seeds_unavailable", extra={"err": str(e)[:200]})
                seeds = []
            raw_found += len(seeds)
            for candidate in seeds:
                if take(candidate) and len(picked) >= limit:
                    break

        if not picked:
            if raw_found > 0:
                # everything the sources offered is already known or
                # cooling down — a normal steady state for a cron run,
                # not an error.
                logger.info(
                    "discovery_all_known",
                    extra={"returned": 0, "excluded_total": len(exclude)},
                )
                return []
            raise DiscoveryError(
                "no candidates: both search and seeds returned nothing "
                f"(seeds_path={self._seeds_path!r})"
            )

        logger.info(
            "discovery_done",
            extra={
                "seeds_path": self._seeds_path,
                "returned": len(picked),
                "from_search": sum(1 for c in picked if c.discovered_via.value == "search"),
                "excluded_dropped": search_dropped,
                "excluded_total": len(exclude),
            },
        )
        return picked[:limit]
