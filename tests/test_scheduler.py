"""Scheduler wiring test."""

from __future__ import annotations

from src.pipeline.orchestrator import PipelineOrchestrator
from src.scheduler import build_scheduler

from tests.conftest import FakeCRM, FakeOutreach, FakeQualifier, FakeRepo


def test_build_scheduler_registers_daily_job() -> None:
    repo = FakeRepo()
    orchestrator = PipelineOrchestrator(
        discovery=None,  # type: ignore[arg-type]
        enricher=None,  # type: ignore[arg-type]
        qualifier=FakeQualifier(),
        qualifier_name="fake",
        verifier=None,  # type: ignore[arg-type]
        repo=repo,
        crm=FakeCRM(),
        crm_backend="fake",
        outreach=FakeOutreach(),
    )
    scheduler = build_scheduler(orchestrator, cron="0 6 * * *", limit=10)
    job = scheduler.get_job("daily_pipeline")
    assert job is not None
    assert job.kwargs is not None
    assert job.kwargs.get("limit") == 10
