"""Orchestrator unit tests: run lock, candidate parallelism, artifacts."""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest
from src.contracts import (
    Candidate,
    EnrichedCompany,
    LeadQualification,
    VerificationStatus,
    VerifiedLead,
    Verifier,
    utcnow,
)
from src.exceptions import PipelineBusyError
from src.pipeline.orchestrator import PipelineOrchestrator, RunResult

from tests.conftest import (
    FakeCRM,
    FakeOutreach,
    FakeQualifier,
    FakeRepo,
    make_candidate,
    make_enriched,
    make_qualification,
)


class ListDiscovery:
    """DiscoveryProvider returning a fixed candidate list."""

    def __init__(self, urls: list[str]) -> None:
        self._candidates: list[Candidate] = [make_candidate(url) for url in urls]
        self.exclude_domains_seen: list[set[str]] = []

    async def discover(
        self, limit: int, *, exclude_domains: set[str] | None = None
    ) -> list[Candidate]:
        self.exclude_domains_seen.append(exclude_domains or set())
        return self._candidates[:limit]


class FakeVerifier:
    """Verifier stub that always passes."""

    def __init__(self, repo: FakeRepo) -> None:
        self._repo = repo

    async def verify(
        self, company: EnrichedCompany, qualification: LeadQualification
    ) -> VerifiedLead:
        return VerifiedLead(
            company=company,
            qualification=qualification,
            status=VerificationStatus.PASSED,
            rejection_reasons=[],
            verified_at=utcnow(),
        )


class RecordingReporter:
    """RunReporter stub; can be told to fail like a full disk."""

    def __init__(self, fail: bool = False) -> None:
        self.written: list[RunResult] = []
        self.fail = fail

    def path_for(self, run_id: str) -> Path:
        return Path(f"/reports/{run_id}.json")

    def write(self, result: RunResult) -> Path:
        if self.fail:
            raise OSError("disk full")
        self.written.append(result)
        return self.path_for(result.run_id)


class RecordingNotifier:
    """RunNotifier stub recording notified results."""

    def __init__(self) -> None:
        self.notified: list[RunResult] = []

    async def notify(self, result: RunResult) -> None:
        self.notified.append(result)


def build_orchestrator(
    discovery: ListDiscovery,
    enricher: object,
    repo: FakeRepo | None = None,
    crm: FakeCRM | None = None,
    outreach: FakeOutreach | None = None,
    concurrency: int = 3,
    reporter: RecordingReporter | None = None,
    notifier: RecordingNotifier | None = None,
    verifier: Verifier | None = None,
) -> PipelineOrchestrator:
    active_repo = repo if repo is not None else FakeRepo()
    return PipelineOrchestrator(
        discovery=discovery,
        enricher=enricher,  # type: ignore[arg-type]
        qualifier=FakeQualifier(default=make_qualification()),
        qualifier_name="fake",
        verifier=verifier if verifier is not None else FakeVerifier(active_repo),
        repo=active_repo,
        crm=crm if crm is not None else FakeCRM(),
        crm_backend="fake",
        outreach=outreach if outreach is not None else FakeOutreach(),
        concurrency=concurrency,
        reporter=reporter,
        notifier=notifier,
    )


class TestRunLock:
    async def test_concurrent_run_raises_busy(self) -> None:
        release = asyncio.Event()
        repo = FakeRepo()

        class SlowEnricher:
            async def enrich(self, candidate: object) -> EnrichedCompany:
                await release.wait()
                return make_enriched(candidate=candidate)  # type: ignore[arg-type]

        orchestrator = build_orchestrator(ListDiscovery(["https://a.com"]), SlowEnricher(), repo)
        first = asyncio.create_task(orchestrator.run(limit=5))
        await asyncio.sleep(0)  # let the first run grab the lock
        assert orchestrator.busy is True

        with pytest.raises(PipelineBusyError):
            await orchestrator.run(limit=5)

        release.set()
        result = await first
        assert result.candidates == 1
        assert orchestrator.busy is False

    async def test_sequential_runs_allowed(self) -> None:
        repo = FakeRepo()

        class FastEnricher:
            async def enrich(self, candidate: object) -> EnrichedCompany:
                return make_enriched(candidate=candidate)  # type: ignore[arg-type]

        orchestrator = build_orchestrator(ListDiscovery(["https://a.com"]), FastEnricher(), repo)
        first = await orchestrator.run(limit=5)
        second = await orchestrator.run(limit=5)
        assert first.candidates == 1
        assert second.duplicates == 1  # domain stored by the first run


class TestParallelProcessing:
    async def test_candidates_run_concurrently_up_to_semaphore(self) -> None:
        repo = FakeRepo()
        state = {"active": 0, "max_active": 0}
        lock = asyncio.Lock()

        class TrackingEnricher:
            async def enrich(self, candidate: object) -> EnrichedCompany:
                async with lock:
                    state["active"] += 1
                    state["max_active"] = max(state["max_active"], state["active"])
                await asyncio.sleep(0.01)  # simulate I/O
                async with lock:
                    state["active"] -= 1
                return make_enriched(candidate=candidate)  # type: ignore[arg-type]

        urls = [f"https://shop{i}.com" for i in range(6)]
        orchestrator = build_orchestrator(
            ListDiscovery(urls), TrackingEnricher(), repo, concurrency=3
        )
        result = await orchestrator.run(limit=10)

        assert result.candidates == 6
        assert result.enriched == 6
        assert result.saved == 6
        assert result.errors == []
        assert state["max_active"] == 3  # semaphore capped the parallelism
        assert state["active"] == 0  # everything finished cleanly

    async def test_concurrency_one_is_sequential(self) -> None:
        repo = FakeRepo()
        state = {"active": 0, "max_active": 0}
        lock = asyncio.Lock()

        class TrackingEnricher:
            async def enrich(self, candidate: object) -> EnrichedCompany:
                async with lock:
                    state["active"] += 1
                    state["max_active"] = max(state["max_active"], state["active"])
                await asyncio.sleep(0.005)
                async with lock:
                    state["active"] -= 1
                return make_enriched(candidate=candidate)  # type: ignore[arg-type]

        urls = [f"https://shop{i}.com" for i in range(4)]
        orchestrator = build_orchestrator(
            ListDiscovery(urls), TrackingEnricher(), repo, concurrency=1
        )
        result = await orchestrator.run(limit=10)
        assert result.enriched == 4
        assert state["max_active"] == 1


class TestExcludedDomains:
    async def test_known_and_cooling_domains_passed_to_discovery(self) -> None:
        """Discovery receives stored + cooling domains BEFORE the limit cut."""
        from datetime import timedelta

        from src.contracts import AttemptStatus

        class RecordingAttempts:
            async def record_attempt(self, domain: str, status: AttemptStatus) -> None:
                return None

            async def list_cooling_domains(
                self, cooldown: timedelta, limit: int = 10_000
            ) -> set[str]:
                return {"cooling.com"}

        class FastEnricher:
            async def enrich(self, candidate: object) -> EnrichedCompany:
                return make_enriched(candidate=candidate)  # type: ignore[arg-type]

        discovery = ListDiscovery(["https://a.com"])
        repo = FakeRepo(existing_domains={"known.com"})
        orchestrator = PipelineOrchestrator(
            discovery=discovery,
            enricher=FastEnricher(),
            qualifier=FakeQualifier(default=make_qualification()),
            qualifier_name="fake",
            verifier=FakeVerifier(repo),
            repo=repo,
            crm=FakeCRM(),
            crm_backend="fake",
            outreach=FakeOutreach(),
            attempts=RecordingAttempts(),
        )

        await orchestrator.run(limit=5)

        assert discovery.exclude_domains_seen == [{"known.com", "cooling.com"}]


class TestRunOutcomes:
    async def test_qualified_lead_outcome_carries_full_details(self) -> None:
        class FastEnricher:
            async def enrich(self, candidate: object) -> EnrichedCompany:
                return make_enriched(candidate=candidate)  # type: ignore[arg-type]

        repo = FakeRepo()
        crm = FakeCRM()
        orchestrator = build_orchestrator(
            ListDiscovery(["https://shop.example"]), FastEnricher(), repo, crm
        )
        result = await orchestrator.run(limit=5)

        assert len(result.outcomes) == 1
        outcome = result.outcomes[0]
        assert outcome.domain == "shop.example"
        assert outcome.company == "Test Shop"
        assert outcome.platform == "shopify"
        assert outcome.score == 80
        assert outcome.status == "passed"
        assert outcome.qualified is True
        assert outcome.crm_record_id == "rec-1"
        assert outcome.duplicate is False
        assert outcome.error == ""

    async def test_needs_review_outcome_carries_rejection_reasons(self) -> None:
        """A soft-rule violation must be visible in the report outcome —
        the answer to "score 80 but not qualified?" (ADR-003/010)."""

        class FastEnricher:
            async def enrich(self, candidate: object) -> EnrichedCompany:
                return make_enriched(candidate=candidate)  # type: ignore[arg-type]

        class ReviewVerifier:
            def __init__(self, repo: FakeRepo) -> None:
                self._repo = repo

            async def verify(
                self, company: EnrichedCompany, qualification: LeadQualification
            ) -> VerifiedLead:
                return VerifiedLead(
                    company=company,
                    qualification=qualification,
                    status=VerificationStatus.NEEDS_REVIEW,
                    rejection_reasons=[
                        "Evidence cites a page that was never fetched: https://shop.example/pricing"
                    ],
                    verified_at=utcnow(),
                )

        crm = FakeCRM()
        repo = FakeRepo()
        orchestrator = build_orchestrator(
            ListDiscovery(["https://shop.example"]),
            FastEnricher(),
            repo,
            crm=crm,
            verifier=ReviewVerifier(repo),
        )
        result = await orchestrator.run(limit=5)

        assert result.needs_review == 1
        outcome = result.outcomes[0]
        assert outcome.status == "needs_review"
        assert outcome.qualified is False
        assert outcome.rejection_reasons == [
            "Evidence cites a page that was never fetched: https://shop.example/pricing"
        ]
        # a needs-review lead is never pushed to the CRM
        assert outcome.crm_record_id == ""
        assert crm.pushed == []

    async def test_duplicate_outcome_is_reported(self) -> None:
        class FastEnricher:
            async def enrich(self, candidate: object) -> EnrichedCompany:
                return make_enriched(candidate=candidate)  # type: ignore[arg-type]

        orchestrator = build_orchestrator(ListDiscovery(["https://a.com"]), FastEnricher())
        await orchestrator.run(limit=5)
        second = await orchestrator.run(limit=5)

        assert second.duplicates == 1
        assert second.outcomes[0].duplicate is True
        assert second.outcomes[0].qualified is False

    async def test_crm_failure_keeps_qualified_flag_and_error(self) -> None:
        class FastEnricher:
            async def enrich(self, candidate: object) -> EnrichedCompany:
                return make_enriched(candidate=candidate)  # type: ignore[arg-type]

        repo = FakeRepo()
        crm = FakeCRM(fail_domains={"shop.example"})
        orchestrator = build_orchestrator(
            ListDiscovery(["https://shop.example"]), FastEnricher(), repo, crm
        )
        result = await orchestrator.run(limit=5)

        assert result.qualified == 1
        assert result.pushed == 0
        outcome = result.outcomes[0]
        assert outcome.qualified is True  # the lead is still qualified
        assert outcome.crm_record_id == ""
        assert outcome.error.startswith("crm shop.example:")

    async def test_outbox_redelivery_from_next_run_is_reported(self) -> None:
        """A lead that failed CRM delivery is redelivered by the NEXT run
        and shows up in that run's outcomes (outbox semantics)."""

        class FastEnricher:
            async def enrich(self, candidate: object) -> EnrichedCompany:
                return make_enriched(candidate=candidate)  # type: ignore[arg-type]

        repo = FakeRepo()
        broken = build_orchestrator(
            ListDiscovery(["https://shop.example"]),
            FastEnricher(),
            repo,
            crm=FakeCRM(fail_domains={"shop.example"}),
        )
        first = await broken.run(limit=5)
        assert first.pushed == 0

        # Fresh run with a healthy CRM: outbox re-push at run start.
        recovered = build_orchestrator(
            ListDiscovery(["https://other.example"]),
            FastEnricher(),
            repo,
            crm=FakeCRM(),
        )
        second = await recovered.run(limit=5)

        assert second.crm_retried == 1
        redelivered = [o for o in second.outcomes if o.domain == "shop.example"]
        assert len(redelivered) == 1
        assert redelivered[0].qualified is True
        assert redelivered[0].crm_record_id == "rec-1"


class TestRedeliverOutbox:
    async def test_redelivers_pending_leads_without_discovery(self) -> None:
        class FastEnricher:
            async def enrich(self, candidate: object) -> EnrichedCompany:
                return make_enriched(candidate=candidate)  # type: ignore[arg-type]

        repo = FakeRepo()
        broken = build_orchestrator(
            ListDiscovery(["https://shop.example"]),
            FastEnricher(),
            repo,
            crm=FakeCRM(fail_domains={"shop.example"}),
        )
        await broken.run(limit=5)

        orchestrator = build_orchestrator(
            ListDiscovery(["https://never-discovered.example"]),
            FastEnricher(),
            repo,
            crm=FakeCRM(),
        )
        result = await orchestrator.redeliver_outbox()

        assert result.candidates == 0  # no discovery happened
        assert result.crm_retried == 1
        assert result.outcomes[0].domain == "shop.example"
        assert result.outcomes[0].crm_record_id == "rec-1"
        assert result.errors == []

    async def test_redeliver_with_empty_outbox_is_a_noop(self) -> None:
        class FastEnricher:
            async def enrich(self, candidate: object) -> EnrichedCompany:
                return make_enriched(candidate=candidate)  # type: ignore[arg-type]

        orchestrator = build_orchestrator(ListDiscovery(["https://a.com"]), FastEnricher())
        result = await orchestrator.redeliver_outbox()

        assert result.crm_retried == 0
        assert result.outcomes == []

    async def test_redeliver_busy_raises(self) -> None:
        repo = FakeRepo()
        release = asyncio.Event()

        class SlowEnricher:
            async def enrich(self, candidate: object) -> EnrichedCompany:
                await release.wait()
                return make_enriched(candidate=candidate)  # type: ignore[arg-type]

        orchestrator = build_orchestrator(ListDiscovery(["https://a.com"]), SlowEnricher(), repo)
        first = asyncio.create_task(orchestrator.run(limit=5))
        await asyncio.sleep(0)

        with pytest.raises(PipelineBusyError):
            await orchestrator.redeliver_outbox()

        release.set()
        await first


class TestRunArtifacts:
    async def test_reporter_writes_report_and_stamps_path(self) -> None:
        class FastEnricher:
            async def enrich(self, candidate: object) -> EnrichedCompany:
                return make_enriched(candidate=candidate)  # type: ignore[arg-type]

        reporter = RecordingReporter()
        orchestrator = build_orchestrator(
            ListDiscovery(["https://a.com"]), FastEnricher(), reporter=reporter
        )
        result = await orchestrator.run(limit=5)

        assert reporter.written == [result]  # same object, fully populated
        assert result.report_path == f"/reports/{result.run_id}.json"
        assert result.outcomes[0].crm_record_id == "rec-1"  # outcome is final

    async def test_reporter_failure_does_not_break_run(self) -> None:
        class FastEnricher:
            async def enrich(self, candidate: object) -> EnrichedCompany:
                return make_enriched(candidate=candidate)  # type: ignore[arg-type]

        reporter = RecordingReporter(fail=True)
        orchestrator = build_orchestrator(
            ListDiscovery(["https://a.com"]), FastEnricher(), reporter=reporter
        )
        result = await orchestrator.run(limit=5)

        assert result.candidates == 1
        assert result.qualified == 1
        assert result.report_path == ""  # degraded, not failed

    async def test_notifier_receives_result(self) -> None:
        class FastEnricher:
            async def enrich(self, candidate: object) -> EnrichedCompany:
                return make_enriched(candidate=candidate)  # type: ignore[arg-type]

        notifier = RecordingNotifier()
        orchestrator = build_orchestrator(
            ListDiscovery(["https://a.com"]), FastEnricher(), notifier=notifier
        )
        result = await orchestrator.run(limit=5)

        assert notifier.notified == [result]
        assert notifier.notified[0].pushed == 1
