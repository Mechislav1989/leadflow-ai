"""APScheduler wiring: run the pipeline on a cron schedule (UTC)."""

from __future__ import annotations

from apscheduler.schedulers.asyncio import AsyncIOScheduler
from apscheduler.triggers.cron import CronTrigger

from src.exceptions import LeadFlowError, PipelineBusyError
from src.logging_conf import get_logger
from src.pipeline.orchestrator import PipelineOrchestrator

logger = get_logger(__name__)


async def _run_scheduled(orchestrator: PipelineOrchestrator, limit: int) -> None:
    """Job wrapper: a raising cron job must not crash the scheduler."""
    try:
        result = await orchestrator.run(limit=limit)
        logger.info("scheduled_run_done", extra={"run_id": result.run_id})
    except PipelineBusyError:
        # a manual run is in progress — skip this tick, the lock protects us
        logger.warning("scheduled_run_skipped_busy")
    except LeadFlowError as e:
        logger.error("scheduled_run_failed", extra={"err": str(e)})


def build_scheduler(orchestrator: PipelineOrchestrator, cron: str, limit: int) -> AsyncIOScheduler:
    """Daily pipeline scheduler (cron in UTC, e.g. PIPELINE_CRON='0 6 * * *')."""
    scheduler = AsyncIOScheduler(timezone="UTC")
    scheduler.add_job(
        _run_scheduled,
        CronTrigger.from_crontab(cron, timezone="UTC"),
        kwargs={"orchestrator": orchestrator, "limit": limit},
        id="daily_pipeline",
        misfire_grace_time=3600,
        coalesce=True,
    )
    return scheduler
