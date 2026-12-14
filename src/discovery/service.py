"""SeedDiscovery: combines the seed file and an optional search provider."""

from __future__ import annotations

from src.contracts import Candidate
from src.discovery.search import DuckDuckGoSearch
from src.discovery.seeds import load_seeds
from src.exceptions import DiscoveryError
from src.logging_conf import get_logger

logger = get_logger(__name__)


class MultiSourceDiscovery:
    """DiscoveryProvider implementation.

    Combines search results (primary) with the seed file (optional
    bootstrap). A missing/empty seed file is a warning, not an error —
    only a fully empty result raises.
    """

    def __init__(self, seeds_path: str, search: DuckDuckGoSearch | None = None) -> None:
        self._seeds_path = seeds_path
        self._search = search

    async def discover(self, limit: int) -> list[Candidate]:
        """Return up to ``limit`` unique candidates (domain-deduplicated)."""
        candidates: list[Candidate] = []

        if self._search is not None:
            try:
                candidates.extend(await self._search.search(limit))
            except DiscoveryError as e:
                logger.warning("search_failed", extra={"err": str(e)})

        try:
            candidates.extend(load_seeds(self._seeds_path))
        except DiscoveryError as e:
            logger.warning("seeds_unavailable", extra={"err": str(e)[:200]})

        if not candidates:
            raise DiscoveryError(
                "no candidates: both search and seeds returned nothing "
                f"(seeds_path={self._seeds_path!r})"
            )

        unique: list[Candidate] = []
        seen: set[str] = set()
        for candidate in candidates:
            if candidate.domain in seen:
                continue
            seen.add(candidate.domain)
            unique.append(candidate)

        result = unique[:limit]
        logger.info(
            "discovery_done",
            extra={
                "seeds_path": self._seeds_path,
                "returned": len(result),
                "from_search": sum(1 for c in result if c.discovered_via.value == "search"),
            },
        )
        return result
