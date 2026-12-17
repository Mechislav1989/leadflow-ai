"""API tests: endpoints delegate to fakes installed on app.state."""

from __future__ import annotations

from pathlib import Path

import pytest
from src.api.main import create_app
from src.config import Settings
from src.exceptions import PipelineBusyError
from src.pipeline.orchestrator import RunResult
from src.pipeline.report import LeadOutcome
from starlette.testclient import TestClient

from tests.conftest import FakeRepo, make_verified_lead


class FakeOrchestrator:
    """Orchestrator stub for endpoint tests."""

    def __init__(self, result: RunResult, busy: bool = False) -> None:
        self.result = result
        self.busy = busy
        self.calls: list[dict[str, object]] = []

    async def run(self, limit: int = 10, dry_run: bool = False) -> RunResult:
        """Record the call and return the canned result (or 409-raise)."""
        self.calls.append({"limit": limit, "dry_run": dry_run})
        if self.busy:
            raise PipelineBusyError("pipeline run already in progress")
        return self.result


def _make_client(orchestrator: object, repo: FakeRepo) -> TestClient:
    """TestClient with fakes installed on app.state (no lifespan)."""
    app = create_app()
    app.state.orchestrator = orchestrator
    app.state.lead_repo = repo
    return TestClient(app)


def _run_result() -> RunResult:
    return RunResult(
        run_id="abc123",
        qualifier="heuristic",
        crm_backend="local-file",
        dry_run=False,
        candidates=3,
        enriched=3,
        qualified=1,
        pushed=1,
        report_path="data/reports/abc123.json",
        outcomes=[
            LeadOutcome(
                domain="shop.example",
                platform="shopify",
                score=80,
                status="passed",
                qualified=True,
                crm_record_id="rec-1",
            )
        ],
    )


class TestEndpoints:
    def test_health(self) -> None:
        client = TestClient(create_app())
        response = client.get("/health")
        assert response.status_code == 200
        assert response.json() == {"status": "ok"}

    def test_run_pipeline_delegates(self) -> None:
        orchestrator = FakeOrchestrator(_run_result())
        client = _make_client(orchestrator, FakeRepo())
        response = client.post("/pipeline/run", json={"limit": 5, "dry_run": False})
        assert response.status_code == 200
        body = response.json()
        assert body["run_id"] == "abc123"
        assert body["candidates"] == 3
        assert orchestrator.calls == [{"limit": 5, "dry_run": False}]

    def test_run_pipeline_returns_outcomes_and_report_path(self) -> None:
        """The run response carries per-lead outcomes + the report file
        path, so n8n / callers can show 'where the result is' (ADR-010)."""
        orchestrator = FakeOrchestrator(_run_result())
        client = _make_client(orchestrator, FakeRepo())
        body = client.post("/pipeline/run", json={"limit": 5}).json()
        assert body["report_path"] == "data/reports/abc123.json"
        assert body["outcomes"][0]["domain"] == "shop.example"
        assert body["outcomes"][0]["crm_record_id"] == "rec-1"
        assert body["outcomes"][0]["qualified"] is True

    def test_run_pipeline_validates_limit(self) -> None:
        orchestrator = FakeOrchestrator(_run_result())
        client = _make_client(orchestrator, FakeRepo())
        assert client.post("/pipeline/run", json={"limit": 0}).status_code == 422
        assert client.post("/pipeline/run", json={"limit": 101}).status_code == 422
        assert orchestrator.calls == []

    def test_run_pipeline_busy_returns_409(self) -> None:
        orchestrator = FakeOrchestrator(_run_result(), busy=True)
        client = _make_client(orchestrator, FakeRepo())
        response = client.post("/pipeline/run", json={"limit": 5})
        assert response.status_code == 409
        assert "in progress" in response.json()["detail"]

    def test_leads_listing(self) -> None:
        repo = FakeRepo()
        repo.saved.append(make_verified_lead(domain="a.com"))
        client = _make_client(FakeOrchestrator(_run_result()), repo)
        response = client.get("/leads?limit=5")
        assert response.status_code == 200
        body = response.json()
        assert body["count"] == 1
        assert body["items"][0]["domain"] == "a.com"

    def test_leads_unknown_status_422(self) -> None:
        client = _make_client(FakeOrchestrator(_run_result()), FakeRepo())
        response = client.get("/leads?status=bogus")
        assert response.status_code == 422

    def test_runtime_not_initialized_503(self) -> None:
        client = TestClient(create_app())  # no state installed (lifespan skipped)
        assert client.post("/pipeline/run", json={"limit": 1}).status_code == 503
        assert client.get("/leads").status_code == 503


class TestLifespan:
    def test_full_app_boots(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.chdir(tmp_path)
        (tmp_path / "data").mkdir()
        (tmp_path / "data" / "seed_urls.txt").write_text("https://example.com\n")
        settings = Settings(
            database_url="sqlite+aiosqlite:///:memory:",
            seeds_path=str(tmp_path / "data" / "seed_urls.txt"),
            local_crm_path=str(tmp_path / "data" / "leads.jsonl"),
            scheduler_enabled=False,
            log_level="WARNING",
        )
        app = create_app(settings)
        with TestClient(app) as client:
            assert client.get("/health").json() == {"status": "ok"}
            assert client.get("/leads").json() == {"items": [], "count": 0}
