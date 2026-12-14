"""PipelineOrchestrator: discovery -> enrichment -> qualification -> verification -> storage -> CRM.

Error isolation: one broken candidate never kills the run.
"""

from __future__ import annotations

import asyncio
from datetime import datetime
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field

from src.contracts import (
    Candidate,
    CRMClient,
    DiscoveryProvider,
    Enricher,
    LeadRepository,
    OutreachDraft,
    OutreachWriter,
    Qualifier,
    VerificationStatus,
    VerifiedLead,
    Verifier,
    utcnow,
)
from src.exceptions import (
    CRMError,
    DiscoveryError,
    EnrichmentError,
    OutreachError,
    PipelineBusyError,
    QualificationError,
    StorageError,
    VerificationError,
)
from src.logging_conf import get_logger

logger = get_logger(__name__)

_CRM_RETRY_LIMIT = 50


class RunResult(BaseModel):
    """Counters of one pipeline run (semantics: docs/contracts.md §4)."""

    run_id: str
    qualifier: str
    crm_backend: str
    dry_run: bool
    candidates: int = 0
    duplicates: int = 0
    enriched: int = 0
    qualified: int = 0
    needs_review: int = 0
    rejected: int = 0
    not_qualified: int = 0
    saved: int = 0
    pushed: int = 0
    crm_retried: int = 0
    errors: list[str] = Field(default_factory=list)
    duration_seconds: float = 0.0


class _Outcome(BaseModel):
    """Per-candidate result; merged into RunResult after the gather."""

    model_config = ConfigDict(frozen=True)

    domain: str
    duplicate: bool = False
    enriched: bool = False
    qualified: bool = False
    needs_review: bool = False
    rejected: bool = False
    not_qualified: bool = False
    saved: bool = False
    pushed: bool = False
    error: str | None = None


class PipelineOrchestrator:
    """Composes the pipeline stages; all dependencies are injected."""

    def __init__(
        self,
        discovery: DiscoveryProvider,
        enricher: Enricher,
        qualifier: Qualifier,
        qualifier_name: str,
        verifier: Verifier,
        repo: LeadRepository,
        crm: CRMClient,
        crm_backend: str,
        outreach: OutreachWriter,
        concurrency: int = 3,
    ) -> None:
        self._discovery = discovery
        self._enricher = enricher
        self._qualifier = qualifier
        self._verifier = verifier
        self._repo = repo
        self._crm = crm
        self._outreach = outreach
        self._qualifier_name = qualifier_name
        self._crm_backend = crm_backend
        self._concurrency = concurrency
        self._lock = asyncio.Lock()

    @property
    def repo(self) -> LeadRepository:
        """Repository used for dedup checks (exposed for read paths)."""
        return self._repo

    @property
    def busy(self) -> bool:
        """True while a run is in progress (useful for /health probes)."""
        return self._lock.locked()

    async def run(self, limit: int = 10, dry_run: bool = False) -> RunResult:
        """Run the whole pipeline once (raises PipelineBusyError if busy)."""
        # Safe in a single event loop: acquire() on an unlocked lock
        # completes without yielding control, so nothing can slip in
        # between the check and the acquire.
        if self._lock.locked():
            raise PipelineBusyError("pipeline run already in progress")
        async with self._lock:
            return await self._run_locked(limit, dry_run)

    async def _run_locked(self, limit: int, dry_run: bool) -> RunResult:
        """Actual run body; the lock is already held."""
        started = utcnow()
        result = RunResult(
            run_id=uuid4().hex[:12],
            qualifier=self._qualifier_name,
            crm_backend=self._crm_backend,
            dry_run=dry_run,
        )

        if not dry_run:
            result.crm_retried = await self._retry_unpushed(result)

        try:
            candidates = await self._discovery.discover(limit)
        except DiscoveryError as e:
            result.errors.append(f"discovery: {e}")
            logger.error("pipeline_discovery_failed", extra={"err": str(e)})
            return self._finish(result, started)

        result.candidates = len(candidates)
        logger.info(
            "pipeline_started", extra={"run_id": result.run_id, "candidates": len(candidates)}
        )

        semaphore = asyncio.Semaphore(self._concurrency)

        async def process(candidate: Candidate) -> _Outcome:
            async with semaphore:
                return await self._process_candidate(candidate, dry_run=dry_run)

        outcomes = await asyncio.gather(*(process(c) for c in candidates))
        for outcome in outcomes:
            result.duplicates += outcome.duplicate
            result.enriched += outcome.enriched
            result.qualified += outcome.qualified
            result.needs_review += outcome.needs_review
            result.rejected += outcome.rejected
            result.not_qualified += outcome.not_qualified
            result.saved += outcome.saved
            result.pushed += outcome.pushed
            if outcome.error is not None:
                result.errors.append(outcome.error)

        return self._finish(result, started)

    async def _process_candidate(self, candidate: Candidate, dry_run: bool) -> _Outcome:
        """Process one candidate end-to-end; never raises."""
        domain = candidate.domain

        # Early dedup BEFORE enrichment: repeated cron runs must not
        # re-download pages and re-score (LLM money) known domains.
        try:
            if await self._repo.exists_by_domain(domain):
                logger.info("lead_duplicate_skipped_early", extra={"domain": domain})
                return _Outcome(domain=domain, duplicate=True)
        except StorageError as e:
            return _Outcome(domain=domain, error=f"dedup {domain}: {e}")

        try:
            company = await self._enricher.enrich(candidate)
        except EnrichmentError as e:
            return _Outcome(domain=domain, error=f"enrich {domain}: {e}")

        try:
            qualification = await self._qualifier.qualify(company)
        except QualificationError as e:
            return _Outcome(domain=domain, enriched=True, error=f"qualify {domain}: {e}")

        try:
            lead = await self._verifier.verify(company, qualification)
        except VerificationError as e:
            return _Outcome(domain=domain, enriched=True, error=f"verify {domain}: {e}")

        outcome = _Outcome(domain=domain, enriched=True)

        if lead.status is VerificationStatus.REJECTED:
            logger.info(
                "lead_rejected", extra={"domain": domain, "reasons": lead.rejection_reasons}
            )
            return outcome.model_copy(update={"rejected": True})
        if lead.status is VerificationStatus.NEEDS_REVIEW:
            outcome = outcome.model_copy(update={"needs_review": True})
        elif lead.qualification.is_qualified:
            outcome = outcome.model_copy(update={"qualified": True})
        else:
            outcome = outcome.model_copy(update={"not_qualified": True})

        if dry_run:
            return outcome

        try:
            await self._repo.save(lead)
            outcome = outcome.model_copy(update={"saved": True})
        except StorageError as e:
            return outcome.model_copy(update={"error": f"save {domain}: {e}"})

        if lead.status is VerificationStatus.PASSED and lead.qualification.is_qualified:
            outcome = await self._push_to_crm(lead, outcome)

        return outcome

    async def _push_to_crm(self, lead: VerifiedLead, outcome: _Outcome) -> _Outcome:
        """Draft the outreach email and push the lead to the CRM."""
        domain = lead.company.candidate.domain
        # Drafting failure must not lose the lead — push without a draft.
        draft: OutreachDraft | None = None
        try:
            draft = await self._outreach.draft(lead)
        except OutreachError as e:
            logger.warning("outreach_failed", extra={"domain": domain, "err": str(e)[:200]})
        try:
            record_id = await self._crm.push(lead, draft)
        except CRMError as e:
            # Lead stays saved with crm_record_id NULL -> retried next run.
            return outcome.model_copy(update={"error": f"crm {domain}: {e}"})
        try:
            await self._repo.mark_crm_pushed(domain, record_id)
        except StorageError as e:
            # Push happened but the marker was not stored: a rare retry
            # may create a duplicate CRM record (ADR-006, trade-off).
            return outcome.model_copy(update={"pushed": True, "error": f"mark {domain}: {e}"})
        return outcome.model_copy(update={"pushed": True})

    async def _retry_unpushed(self, result: RunResult) -> int:
        """Outbox: re-push qualified leads whose CRM push previously failed."""
        try:
            pending = await self._repo.list_unpushed(limit=_CRM_RETRY_LIMIT)
        except StorageError as e:
            result.errors.append(f"crm-retry: {e}")
            return 0
        if not pending:
            return 0
        logger.info("crm_outbox_retry", extra={"count": len(pending)})

        pushed = 0
        for lead in pending:
            domain = lead.company.candidate.domain
            draft: OutreachDraft | None = None
            try:
                draft = await self._outreach.draft(lead)
            except OutreachError as e:
                logger.warning("outreach_failed", extra={"domain": domain, "err": str(e)[:200]})
            try:
                record_id = await self._crm.push(lead, draft)
                await self._repo.mark_crm_pushed(domain, record_id)
                pushed += 1
            except (CRMError, StorageError) as e:
                result.errors.append(f"crm-retry {domain}: {e}")
        logger.info("crm_outbox_done", extra={"pushed": pushed, "total": len(pending)})
        return pushed

    def _finish(self, result: RunResult, started: datetime) -> RunResult:
        """Stamp duration and log the summary."""
        result.duration_seconds = round((utcnow() - started).total_seconds(), 3)
        logger.info(
            "pipeline_done",
            extra={
                "run_id": result.run_id,
                "candidates": result.candidates,
                "duplicates": result.duplicates,
                "enriched": result.enriched,
                "qualified": result.qualified,
                "pushed": result.pushed,
                "crm_retried": result.crm_retried,
                "errors": len(result.errors),
            },
        )
        return result
