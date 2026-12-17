"""FastAPI app: health, pipeline trigger, leads listing.

Endpoints contain no business logic - they only delegate to the
orchestrator and repository installed on app.state by the lifespan.
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI

from src.api.endpoints import router
from src.config import Settings, get_settings
from src.logging_conf import get_logger, setup_logging
from src.runtime import LeadFlowRuntime
from src.scheduler import build_scheduler

logger = get_logger(__name__)


def create_app(settings: Settings | None = None) -> FastAPI:
    """Build the FastAPI application (lifespan wires the runtime)."""

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        active_settings = settings if settings is not None else get_settings()
        setup_logging(active_settings.log_level)
        runtime = LeadFlowRuntime(active_settings)
        await runtime.start()
        app.state.orchestrator = runtime.orchestrator
        app.state.lead_repo = runtime.orchestrator.repo
        scheduler = None
        if active_settings.scheduler_enabled:
            scheduler = build_scheduler(
                runtime.orchestrator,
                active_settings.pipeline_cron,
                active_settings.pipeline_limit,
            )
            scheduler.start()
            logger.info("scheduler_started", extra={"cron": active_settings.pipeline_cron})
        try:
            yield
        finally:
            if scheduler is not None:
                scheduler.shutdown(wait=False)
            await runtime.close()

    app = FastAPI(title="LeadFlow AI", version="1.2.0", lifespan=lifespan)
    app.include_router(router)

    return app


app = create_app()
