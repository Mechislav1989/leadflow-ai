from __future__ import annotations

import asyncio
from urllib.parse import urlsplit
from urllib.robotparser import RobotFileParser

import httpx

from src.logging_conf import get_logger

logger = get_logger(__name__)

# The token is matched by robotparser as a substring inside the
# rule's user-agent (case-insensitive), so "leadflowai" rules apply.
USER_AGENT_TOKEN = "LeadFlowAI"


class RobotGuard:
    """Caches one parsed robots.txt per origin; thread-safe via a lock."""

    def __init__(self, client: httpx.AsyncClient) -> None:
        self._client = client
        self._cache: dict[str, RobotFileParser | None] = {}
        self._lock = asyncio.Lock()

    async def allows(self, url: str) -> bool:
        """True when robots.txt permits fetching ``url`` for our agent."""
        origin = _origin_of(url)
        parser = await self._parser_for(origin)
        if parser is None:
            return True
        allowed = parser.can_fetch(USER_AGENT_TOKEN, url)
        if not allowed:
            logger.info("robots_disallows", extra={"url": url})
        return allowed

    async def _parser_for(self, origin: str) -> RobotFileParser | None:
        async with self._lock:
            if origin not in self._cache:
                self._cache[origin] = await self._fetch_parser(origin)
            return self._cache[origin]

    async def _fetch_parser(self, origin: str) -> RobotFileParser | None:
        """Fetch and parse robots.txt; never raises (allow on any doubt)."""
        try:
            response = await self._client.get(f"{origin}/robots.txt")
        except Exception as e:  # robots must never break enrichment
            logger.warning("robots_fetch_failed", extra={"origin": origin, "err": type(e).__name__})
            return None
        if response.status_code >= 400:
            if response.status_code >= 500:
                logger.warning(
                    "robots_server_error",
                    extra={"origin": origin, "status": response.status_code},
                )
            return None
        parser = RobotFileParser()
        try:
            parser.parse(response.text.splitlines())
        except Exception as e:  # malformed robots.txt -> allow
            logger.warning("robots_parse_failed", extra={"origin": origin, "err": type(e).__name__})
            return None
        return parser


def _origin_of(url: str) -> str:
    """``https://host`` part of a URL (no path/query)."""
    parts = urlsplit(url)
    return f"{parts.scheme}://{parts.netloc}"
