"""SeedDiscovery: combines the seed file and an optional search provider."""

from __future__ import annotations

from src.contracts import Candidate
from src.discovery.search import DuckDuckGoSearch
from src.discovery.seeds import load_seeds
from src.exceptions import DiscoveryError
from src.logging_conf import get_logger

logger = get_logger(__name__)


class SeedDiscovery:
    """DiscoveryProvider implementation.

    Reads the seed file; when a DuckDuckGoSearch instance is provided,
    appends its results before deduplication and limiting.
    """

    def __init__(self, seeds_path: str, search: DuckDuckGoSearch | None = None) -> None:
        self._seeds_path = seeds_path
        self._search = search

    async def discover(self, limit: int) -> list[Candidate]:
        """Return up to ``limit`` unique candidates (domain-deduplicated)."""
        candidates = load_seeds(self._seeds_path)

        if self._search is not None:
            try:
                found = await self._search.search(limit)
            except DiscoveryError as e:
                logger.warning("search_failed", extra={"err": str(e)})
                found = []
            candidates.extend(found)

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
            extra={"seeds_path": self._seeds_path, "returned": len(result)},
        )
        return result
