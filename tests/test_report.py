"""Run report artifact tests: LeadOutcome, JsonFileReporter, summary text."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from src.pipeline.orchestrator import RunResult
from src.pipeline.report import (
    JsonFileReporter,
    LeadOutcome,
    format_run_summary,
)


def _result_with_outcomes(**overrides: object) -> RunResult:
    """Build a RunResult resembling a real run with one qualified lead."""
    base: dict[str, object] = {
        "run_id": "testrun42",
        "qualifier": "heuristic",
        "crm_backend": "airtable",
        "dry_run": False,
        "candidates": 3,
        "duplicates": 1,
        "enriched": 2,
        "qualified": 1,
        "pushed": 1,
        "report_path": "data/reports/testrun42.json",
        "outcomes": [
            LeadOutcome(
                domain="shop.example",
                company="Example Shop",
                platform="shopify",
                score=60,
                status="passed",
                qualified=True,
                contact_email="info@example.com",
                crm_record_id="recABC123",
            ),
            LeadOutcome(
                domain="blog.example",
                status="needs_review",
                score=62,
                rejection_reasons=[
                    "Evidence cites a page that was never fetched: https://blog.example/about"
                ],
                error="",
            ),
        ],
    }
    base.update(overrides)
    return RunResult.model_validate(base)


class TestJsonFileReporter:
    def test_path_for_is_deterministic(self, tmp_path: Path) -> None:
        reporter = JsonFileReporter(tmp_path)
        assert reporter.path_for("abc123") == tmp_path / "abc123.json"

    def test_write_creates_valid_json(self, tmp_path: Path) -> None:
        reporter = JsonFileReporter(tmp_path / "reports")
        result = _result_with_outcomes()
        result.report_path = str(reporter.path_for(result.run_id))

        path = reporter.write(result)

        assert path.exists()
        data = json.loads(path.read_text(encoding="utf-8"))
        assert data["run_id"] == "testrun42"
        assert data["report_path"] == str(path)
        assert data["outcomes"][0]["domain"] == "shop.example"
        assert data["outcomes"][0]["crm_record_id"] == "recABC123"

    def test_write_overwrites_existing_report(self, tmp_path: Path) -> None:
        reporter = JsonFileReporter(tmp_path)
        result = _result_with_outcomes(qualified=1)
        reporter.write(result)
        reporter.write(_result_with_outcomes(qualified=0))
        data = json.loads(reporter.path_for("testrun42").read_text(encoding="utf-8"))
        assert data["qualified"] == 0

    def test_write_creates_nested_directory(self, tmp_path: Path) -> None:
        reporter = JsonFileReporter(tmp_path / "deep" / "nested" / "reports")
        reporter.write(_result_with_outcomes())
        assert reporter.path_for("testrun42").exists()

    def test_write_failure_raises_oserror_and_leaves_no_tmp(self, tmp_path: Path) -> None:
        # A FILE at the directory path makes mkdir fail -> OSError.
        blocker = tmp_path / "reports"
        blocker.write_text("not a directory", encoding="utf-8")
        reporter = JsonFileReporter(blocker)
        with pytest.raises(OSError):
            reporter.write(_result_with_outcomes())
        assert not list(tmp_path.glob(".*.tmp"))


class TestFormatRunSummary:
    def test_includes_counters_and_qualified_leads(self) -> None:
        summary = format_run_summary(_result_with_outcomes())
        assert "LeadFlow run testrun42 (heuristic → airtable) in" in summary
        assert "Candidates: 3 | duplicates: 1 | enriched: 2" in summary
        assert "shop.example" in summary
        assert "60/100" in summary
        assert "recABC123" in summary
        assert "Full report: data/reports/testrun42.json" in summary

    def test_no_qualified_leads_shows_placeholder(self) -> None:
        result = _result_with_outcomes(qualified=0, pushed=0, outcomes=[], report_path="")
        summary = format_run_summary(result)
        assert "none this run" in summary
        assert "Full report" not in summary  # no artifact to point to

    def test_dry_run_flag_visible(self) -> None:
        summary = format_run_summary(_result_with_outcomes(dry_run=True))
        assert "dry run" in summary

    def test_needs_review_leads_listed_with_reason(self) -> None:
        """A 62/100 lead that is not qualified must explain itself
        right in the summary (ADR-003 visibility)."""
        summary = format_run_summary(_result_with_outcomes())
        assert "Needs review:" in summary
        assert "blog.example" in summary
        assert "62/100" in summary
        assert "Evidence cites a page that was never fetched" in summary

    def test_needs_review_without_reasons_still_listed(self) -> None:
        result = _result_with_outcomes(
            outcomes=[LeadOutcome(domain="review.example", status="needs_review", score=55)]
        )
        summary = format_run_summary(result)
        assert "Needs review:" in summary
        assert "review.example — 55/100" in summary

    def test_no_needs_review_section_when_none(self) -> None:
        result = _result_with_outcomes(
            outcomes=[LeadOutcome(domain="ok.example", status="passed", qualified=True, score=70)]
        )
        summary = format_run_summary(result)
        assert "Needs review:" not in summary

    def test_rejection_reason_is_trimmed_to_one_line(self) -> None:
        long_reason = "word " * 40  # ~200 chars, way over the 90-char cap
        result = _result_with_outcomes(
            outcomes=[
                LeadOutcome(
                    domain="long.example",
                    status="needs_review",
                    score=50,
                    rejection_reasons=[long_reason],
                )
            ]
        )
        line = next(
            line for line in format_run_summary(result).splitlines() if "long.example" in line
        )
        assert len(line) <= 120
        assert line.endswith("…")
