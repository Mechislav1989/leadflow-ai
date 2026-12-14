"""FastAPI app: health, pipeline trigger, leads listing.

Endpoints contain no business logic - they only delegate to the
orchestrator and repository installed on app.state by the lifespan.
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Query, Request

from src.api.schemas import LeadListResponse, RunRequest
from src.config import Settings, get_settings
from src.contracts import LeadRepository, VerificationStatus
from src.exceptions import PipelineBusyError
from src.logging_conf import get_logger, setup_logging
from src.pipeline.orchestrator import PipelineOrchestrator, RunResult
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

    app = FastAPI(title="LeadFlow AI", version="1.1.0", lifespan=lifespan)

    @app.get("/health")
    async def health() -> dict[str, str]:
        """Liveness probe."""
        return {"status": "ok"}

    @app.post("/pipeline/run", response_model=RunResult)
    async def run_pipeline(request: Request, body: RunRequest) -> RunResult:
        """Trigger one pipeline run (409 if a run is already in progress)."""
        orchestrator: PipelineOrchestrator | None = getattr(request.app.state, "orchestrator", None)
        if orchestrator is None:
            raise HTTPException(status_code=503, detail="runtime not initialized")
        try:
            return await orchestrator.run(limit=body.limit, dry_run=body.dry_run)
        except PipelineBusyError as e:
            raise HTTPException(status_code=409, detail=str(e)) from e

    @app.get("/leads", response_model=LeadListResponse)
    async def list_leads(
        request: Request,
        status: str | None = Query(default=None),
        limit: int = Query(default=20, ge=1, le=200),
    ) -> LeadListResponse:
        """List recently stored leads, optionally filtered by status."""
        repo: LeadRepository | None = getattr(request.app.state, "lead_repo", None)
        if repo is None:
            raise HTTPException(status_code=503, detail="runtime not initialized")
        parsed_status: VerificationStatus | None = None
        if status is not None:
            try:
                parsed_status = VerificationStatus(status)
            except ValueError as e:
                raise HTTPException(status_code=422, detail=f"unknown status: {status}") from e
        items = await repo.list_recent(limit=limit, status=parsed_status)
        return LeadListResponse(items=items, count=len(items))

    return app


app = create_app()
