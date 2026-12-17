"""LeadFlowRuntime: one place that builds and owns all runtime resources."""

from __future__ import annotations

import httpx
import openai
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession, async_sessionmaker

from src.config import Settings
from src.logging_conf import get_logger
from src.pipeline.factory import build_orchestrator
from src.pipeline.orchestrator import PipelineOrchestrator
from src.storage.repository import build_engine, init_db

logger = get_logger(__name__)

USER_AGENT = "Mozilla/5.0 (compatible; LeadFlowAI/1.0)"


def _openrouter_headers(settings: Settings) -> dict[str, str]:
    """Attribution headers recommended by OpenRouter (X-Title, HTTP-Referer)."""
    headers = {"X-Title": settings.openrouter_app_title}
    if settings.openrouter_app_url:
        headers["HTTP-Referer"] = settings.openrouter_app_url
    return headers


class LeadFlowRuntime:
    """Owns the httpx client, DB engine, LLM client and the orchestrator.

    Used by both the CLI and the FastAPI lifespan, so dependency wiring
    exists exactly once. Call ``await start()`` then ``await close()``.
    """

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.http_client = httpx.AsyncClient(
            timeout=httpx.Timeout(settings.http_timeout_seconds),
            limits=httpx.Limits(max_connections=10, max_keepalive_connections=5),
            headers={"User-Agent": USER_AGENT},
            follow_redirects=True,
        )
        self.llm_client = openai.AsyncOpenAI(
            api_key=settings.openrouter_api_key or "not-set",
            base_url=settings.openrouter_base_url,
            # OpenRouter is OpenAI-compatible  : same SDK, swapped
            # base_url. SDK retries are disabled because backoff+jitter is
            # owned centrally by src/resilience.py.
            max_retries=0,
            default_headers=_openrouter_headers(settings),
        )
        self.engine: AsyncEngine = build_engine(settings.database_url)
        self.session_factory: async_sessionmaker[AsyncSession] = async_sessionmaker(
            self.engine, expire_on_commit=False
        )
        self.orchestrator: PipelineOrchestrator = build_orchestrator(
            settings, self.http_client, self.session_factory, self.llm_client
        )

    async def start(self) -> None:
        """Initialize the database (create tables if missing)."""
        await init_db(self.engine)
        logger.info(
            "runtime_started",
            extra={
                "qualifier": self.settings.llm_provider,
                "crm": "airtable" if self.settings.airtable_enabled else "local-file",
            },
        )

    async def close(self) -> None:
        """Release all owned resources."""
        await self.http_client.aclose()
        await self.llm_client.close()
        await self.engine.dispose()
        logger.info("runtime_closed")
