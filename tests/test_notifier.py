"""SlackNotifier tests: delivery, error swallowing, payload shape."""

from __future__ import annotations

import httpx
import pytest
import respx
from src.pipeline.notify import SlackNotifier
from src.pipeline.orchestrator import RunResult
from src.pipeline.report import LeadOutcome

WEBHOOK = "https://hooks.slack.com/services/T000/B000/xxx"


def _result() -> RunResult:
    return RunResult(
        run_id="run01",
        qualifier="openrouter:openai/gpt-4o-mini",
        crm_backend="airtable",
        dry_run=False,
        candidates=2,
        qualified=1,
        pushed=1,
        report_path="data/reports/run01.json",
        outcomes=[
            LeadOutcome(
                domain="shop.example",
                score=60,
                status="passed",
                qualified=True,
                crm_record_id="recABC",
            )
        ],
    )


class TestSlackNotifier:
    @pytest.mark.asyncio
    async def test_posts_formatted_summary_to_webhook(self) -> None:
        with respx.mock(base_url="https://hooks.slack.com") as mock:
            route = mock.post("/services/T000/B000/xxx").respond(200, json={"ok": True})
            async with httpx.AsyncClient() as client:
                await SlackNotifier(client, WEBHOOK).notify(_result())

        assert route.called
        text = route.calls.last.request.content.decode()
        assert "shop.example" in text
        assert "recABC" in text
        assert "Full report" in text

    @pytest.mark.asyncio
    async def test_http_error_is_swallowed(self) -> None:
        with respx.mock(base_url="https://hooks.slack.com") as mock:
            mock.post("/services/T000/B000/xxx").respond(500)
            async with httpx.AsyncClient() as client:
                # Must not raise: a lost notification never fails the run.
                await SlackNotifier(client, WEBHOOK).notify(_result())

    @pytest.mark.asyncio
    async def test_network_error_is_swallowed(self) -> None:
        with respx.mock(base_url="https://hooks.slack.com") as mock:
            mock.post("/services/T000/B000/xxx").mock(side_effect=httpx.ConnectError("boom"))
            async with httpx.AsyncClient() as client:
                await SlackNotifier(client, WEBHOOK).notify(_result())
