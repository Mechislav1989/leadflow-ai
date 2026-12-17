from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Protocol

from pydantic import BaseModel, ConfigDict, Field

if TYPE_CHECKING:
    from src.pipeline.orchestrator import RunResult


class LeadOutcome(BaseModel):
    """What happened to one candidate domain during a run.

    Public shape exposed in RunResult.outcomes, the JSON report and the
    Slack summary: no internal booleans, no secrets — everything a
    human needs to see "where the result is" for each domain.
    """

    model_config = ConfigDict(frozen=True)

    domain: str
    company: str = ""
    platform: str = ""
    score: int | None = None
    #: passed / needs_review / rejected; "" when the candidate failed
    #: before verification (enrichment or qualification error).
    status: str = ""
    qualified: bool = False
    contact_email: str = ""
    #: CRM record id once delivered (Airtable rec... / local-...).
    crm_record_id: str = ""
    #: Verification messages (hard + soft rules) explaining WHY a lead
    #: is rejected or needs review — e.g. "Qualified but no store
    #: signals" or "Evidence cites a page that was never fetched".
    rejection_reasons: list[str] = Field(default_factory=list)
    duplicate: bool = False
    error: str = ""


class RunReporter(Protocol):
    """Writes the run report artifact."""

    def path_for(self, run_id: str) -> Path: ...

    def write(self, result: RunResult) -> Path: ...


class JsonFileReporter:
    """RunReporter implementation: one pretty JSON file per run.

    ``path_for`` is deterministic (``<reports_dir>/<run_id>.json``), so
    the orchestrator can stamp ``result.report_path`` BEFORE writing —
    the file content then contains its own path.
    """

    def __init__(self, reports_dir: str | Path) -> None:
        self._dir = Path(reports_dir)

    def path_for(self, run_id: str) -> Path:
        """Deterministic report path for a run id."""
        return self._dir / f"{run_id}.json"

    def write(self, result: RunResult) -> Path:
        """Write the report atomically; raises OSError on failure."""
        path = self.path_for(result.run_id)
        self._dir.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(f".{result.run_id}.json.tmp")
        try:
            tmp.write_text(result.model_dump_json(indent=2), encoding="utf-8")
            tmp.replace(path)
        except OSError:
            if tmp.exists():
                tmp.unlink(missing_ok=True)
            raise
        return path


#: Fallback text when a run produced no qualified leads.
_NO_QUALIFIED = "none this run"

#: One-line reason cap for the Slack summary.
_REASON_LENGTH = 90


def _qualified_lines(outcomes: list[LeadOutcome]) -> list[str]:
    """One line per qualified lead: domain, score, delivery status."""
    return [
        f"• {o.domain} — {o.score if o.score is not None else '?'}/100"
        f" → {o.crm_record_id or 'not delivered (outbox will retry)'}"
        for o in outcomes
        if o.qualified
    ]


def _short(reason: str) -> str:
    """Trim a verification reason to a Slack-friendly length."""
    reason = " ".join(reason.split())
    return reason if len(reason) <= _REASON_LENGTH else reason[: _REASON_LENGTH - 1] + "…"


def _needs_review_lines(outcomes: list[LeadOutcome]) -> list[str]:
    """One line per needs-review lead with the first verification reason.

    A "score 62 but not qualified" lead must explain itself right in
    the summary, not only in the JSON report.
    """
    lines: list[str] = []
    for o in outcomes:
        if o.status != "needs_review":
            continue
        reason = f" — {_short(o.rejection_reasons[0])}" if o.rejection_reasons else ""
        lines.append(f"• {o.domain} — {o.score if o.score is not None else '?'}/100{reason}")
    return lines


def format_run_summary(result: RunResult) -> str:
    """Human-readable one-message run summary (used for Slack).

    Pure function over the RunResult contract: counters, the list of
    qualified leads with delivery status, needs-review leads with the
    verification reason that flagged them, and the report file path.
    """
    lines = [
        f"LeadFlow run {result.run_id} ({result.qualifier} → {result.crm_backend}"
        f"{', dry run' if result.dry_run else ''}) in {result.duration_seconds}s",
        f"Candidates: {result.candidates} | duplicates: {result.duplicates}"
        f" | enriched: {result.enriched}",
        f"Qualified: {result.qualified} | needs review: {result.needs_review}"
        f" | not qualified: {result.not_qualified} | rejected: {result.rejected}",
        f"Pushed to CRM: {result.pushed} | outbox retried: {result.crm_retried}"
        f" | errors: {len(result.errors)}",
        "",
    ]
    qualified = _qualified_lines(result.outcomes)
    lines.append("Qualified leads:")
    lines.extend(qualified if qualified else [f"— {_NO_QUALIFIED} —"])
    needs_review = _needs_review_lines(result.outcomes)
    if needs_review:
        lines.append("")
        lines.append("Needs review:")
        lines.extend(needs_review)
    if result.report_path:
        lines.append("")
        lines.append(f"Full report: {result.report_path}")
    return "\n".join(lines)


__all__ = [
    "JsonFileReporter",
    "LeadOutcome",
    "RunReporter",
    "format_run_summary",
]
