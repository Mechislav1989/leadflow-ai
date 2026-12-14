"""Orchestrator unit tests: run lock, candidate parallelism."""

from __future__ import annotations

import asyncio

import pytest
from src.contracts import (
    Candidate,
    EnrichedCompany,
    LeadQualification,
    VerificationStatus,
    VerifiedLead,
    utcnow,
)
from src.exceptions import PipelineBusyError
from src.pipeline.orchestrator import PipelineOrchestrator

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

    async def discover(self, limit: int) -> list[Candidate]:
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


def build_orchestrator(
    discovery: ListDiscovery,
    enricher: object,
    repo: FakeRepo | None = None,
    crm: FakeCRM | None = None,
    outreach: FakeOutreach | None = None,
    concurrency: int = 3,
) -> PipelineOrchestrator:
    active_repo = repo if repo is not None else FakeRepo()
    return PipelineOrchestrator(
        discovery=discovery,
        enricher=enricher,  # type: ignore[arg-type]
        qualifier=FakeQualifier(default=make_qualification()),
        qualifier_name="fake",
        verifier=FakeVerifier(active_repo),
        repo=active_repo,
        crm=crm if crm is not None else FakeCRM(),
        crm_backend="fake",
        outreach=outreach if outreach is not None else FakeOutreach(),
        concurrency=concurrency,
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
