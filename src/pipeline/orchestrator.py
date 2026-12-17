"""PipelineOrchestrator: discovery -> enrichment -> qualification -> verification -> storage -> CRM.

Error isolation: one broken candidate never kills the run.
"""

from __future__ import annotations

import asyncio
from datetime import datetime, timedelta
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field

from src.contracts import (
    AttemptStatus,
    Candidate,
    CRMClient,
    DiscoveryProvider,
    DomainAttemptStore,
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
from src.pipeline.notify import RunNotifier
from src.pipeline.report import LeadOutcome, RunReporter

logger = get_logger(__name__)

_CRM_RETRY_LIMIT = 50


class RunResult(BaseModel):
    """Counters and artifacts of one pipeline run (semantics: docs/contracts.md §4)."""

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
    #: Per-domain outcomes (reporting, ADR-010) — what happened to
    #: every candidate AND every outbox redelivery, human-readable.
    outcomes: list[LeadOutcome] = Field(default_factory=list)
    #: Path of the JSON report artifact, set when a reporter is wired.
    report_path: str = ""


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
    # Report fields (ADR-010) — merged into the public LeadOutcome.
    company: str = ""
    platform: str = ""
    score: int | None = None
    status: str = ""
    contact_email: str = ""
    crm_record_id: str = ""
    #: Verification messages (hard + soft rules) — WHY a lead is
    #: rejected or needs review; the answer to "score 60 but not
    #: qualified?" must be visible in the report, not only in logs.
    rejection_reasons: list[str] = Field(default_factory=list)


def _to_public(outcome: _Outcome) -> LeadOutcome:
    """Merge the internal per-candidate result into the public LeadOutcome."""
    return LeadOutcome(
        domain=outcome.domain,
        company=outcome.company,
        platform=outcome.platform,
        score=outcome.score,
        status=outcome.status,
        qualified=outcome.qualified,
        contact_email=outcome.contact_email,
        crm_record_id=outcome.crm_record_id,
        rejection_reasons=outcome.rejection_reasons,
        duplicate=outcome.duplicate,
        error=outcome.error or "",
    )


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
        attempts: DomainAttemptStore | None = None,
        cooldown: timedelta = timedelta(days=7),
        reporter: RunReporter | None = None,
        notifier: RunNotifier | None = None,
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
        self._attempts = attempts
        self._cooldown = cooldown
        self._reporter = reporter
        self._notifier = notifier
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
            # Known leads + domains cooling down after a failed attempt
            # are excluded BEFORE the limit cut (see ADR-009).
            exclude = await self._excluded_domains()
            candidates = await self._discovery.discover(limit, exclude_domains=exclude)
        except DiscoveryError as e:
            result.errors.append(f"discovery: {e}")
            logger.error("pipeline_discovery_failed", extra={"err": str(e)})
            return await self._finish(result, started)

        if not candidates:
            logger.info("discovery_no_new_candidates")
            return await self._finish(result, started)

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
            result.outcomes.append(_to_public(outcome))
            if outcome.error is not None:
                result.errors.append(outcome.error)

        return await self._finish(result, started)

    async def redeliver_outbox(self) -> RunResult:
        """Re-deliver saved-but-undelivered qualified leads, no discovery.

        The outbox read path reuses stored outreach drafts. Use after a
        CRM backend switch (JSONL → Airtable): pair it with
        ``repo.reset_legacy_crm_delivery()`` — see
        ``python -m src redeliver-crm``.
        """
        if self._lock.locked():
            raise PipelineBusyError("pipeline run already in progress")
        async with self._lock:
            started = utcnow()
            result = RunResult(
                run_id=uuid4().hex[:12],
                qualifier=self._qualifier_name,
                crm_backend=self._crm_backend,
                dry_run=False,
            )
            result.crm_retried = await self._retry_unpushed(result)
            return await self._finish(result, started)

    async def _excluded_domains(self) -> set[str]:
        """Domains discovery must not return: stored leads + cooling ones.

        Best-effort: a storage hiccup degrades to re-checking the
        per-candidate dedup path instead of failing the run.
        """
        excluded: set[str] = set()
        try:
            excluded |= await self._repo.list_all_domains()
        except StorageError as e:
            logger.warning("exclusion_list_failed", extra={"err": str(e)[:200]})
        if self._attempts is not None:
            try:
                excluded |= await self._attempts.list_cooling_domains(self._cooldown)
            except StorageError as e:
                logger.warning("exclusion_list_failed", extra={"err": str(e)[:200]})
        return excluded

    async def _process_candidate(self, candidate: Candidate, dry_run: bool) -> _Outcome:
        """Process one candidate end-to-end; never raises."""
        try:
            return await self._process_candidate_inner(candidate, dry_run)
        except Exception as e:  # last line of defence (ADR-009)
            # An unexpected bug (SDK quirk, encoding error, ...) must
            # cost one candidate, not the whole run.
            logger.exception("candidate_unexpected_error", extra={"domain": candidate.domain})
            return _Outcome(
                domain=candidate.domain,
                error=f"{candidate.domain}: unexpected {type(e).__name__}: {e}",
            )

    async def _process_candidate_inner(self, candidate: Candidate, dry_run: bool) -> _Outcome:
        """The happy/error paths of one candidate (see _process_candidate)."""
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
            await self._record_attempt(domain, AttemptStatus.UNREACHABLE)
            return _Outcome(domain=domain, error=f"enrich {domain}: {e}")

        try:
            qualification = await self._qualifier.qualify(company)
        except QualificationError as e:
            # Provider problem, not a domain verdict: no cooldown record.
            return _Outcome(domain=domain, enriched=True, error=f"qualify {domain}: {e}")

        try:
            lead = await self._verifier.verify(company, qualification)
        except VerificationError as e:
            return _Outcome(domain=domain, enriched=True, error=f"verify {domain}: {e}")

        outcome = _Outcome(
            domain=domain,
            enriched=True,
            company=lead.company.name or "",
            platform=lead.company.platform.value,
            score=lead.qualification.score,
            status=lead.status.value,
            contact_email=lead.company.contact_email or "",
            rejection_reasons=lead.rejection_reasons,
        )

        if lead.status is VerificationStatus.REJECTED:
            await self._record_attempt(domain, AttemptStatus.REJECTED)
            logger.info(
                "lead_rejected", extra={"domain": domain, "reasons": lead.rejection_reasons}
            )
            return outcome.model_copy(update={"rejected": True})
        if lead.status is VerificationStatus.NEEDS_REVIEW:
            outcome = outcome.model_copy(update={"needs_review": True})
        elif lead.qualification.is_qualified:
            outcome = outcome.model_copy(update={"qualified": True})
        else:
            await self._record_attempt(domain, AttemptStatus.NOT_QUALIFIED)
            outcome = outcome.model_copy(update={"not_qualified": True})

        if dry_run:
            return outcome

        # Draft BEFORE saving so the email travels inside the payload:
        # CRM retries then reuse the stored draft (ADR-009).
        if lead.status is VerificationStatus.PASSED and lead.qualification.is_qualified:
            draft = await self._draft(lead)
            if draft is not None:
                lead = lead.model_copy(update={"outreach_draft": draft})

        try:
            await self._repo.save(lead)
            outcome = outcome.model_copy(update={"saved": True})
        except StorageError as e:
            return outcome.model_copy(update={"error": f"save {domain}: {e}"})

        if lead.status is VerificationStatus.PASSED and lead.qualification.is_qualified:
            outcome = await self._push_to_crm(lead, outcome)

        return outcome

    async def _draft(self, lead: VerifiedLead) -> OutreachDraft | None:
        """Draft the outreach email; never raises (None = no draft).

        In LLM mode the writer already falls back to the template
        (FallbackOutreachWriter); None here means even the template
        failed — the lead is then pushed without a draft.
        """
        domain = lead.company.candidate.domain
        try:
            return await self._outreach.draft(lead)
        except OutreachError as e:
            logger.warning("outreach_failed", extra={"domain": domain, "err": str(e)[:200]})
            return None

    async def _record_attempt(self, domain: str, status: AttemptStatus) -> None:
        """Best-effort attempt tracking for the discovery cooldown."""
        if self._attempts is None:
            return
        try:
            await self._attempts.record_attempt(domain, status)
        except StorageError as e:
            logger.warning("attempt_record_failed", extra={"domain": domain, "err": str(e)[:200]})

    async def _push_to_crm(self, lead: VerifiedLead, outcome: _Outcome) -> _Outcome:
        """Push the lead (with its stored draft) to the CRM."""
        domain = lead.company.candidate.domain
        try:
            record_id = await self._crm.push(lead, lead.outreach_draft)
        except CRMError as e:
            # Lead stays saved with crm_record_id NULL -> retried next run.
            return outcome.model_copy(update={"error": f"crm {domain}: {e}"})
        try:
            await self._repo.mark_crm_pushed(domain, record_id)
        except StorageError as e:
            # Push happened but the marker was not stored: a rare retry
            # may create a duplicate CRM record (ADR-006, trade-off).
            return outcome.model_copy(
                update={"pushed": True, "crm_record_id": record_id, "error": f"mark {domain}: {e}"}
            )
        return outcome.model_copy(update={"pushed": True, "crm_record_id": record_id})

    async def _retry_unpushed(self, result: RunResult) -> int:
        """Outbox: re-push qualified leads whose CRM push previously failed.

        The draft stored in the lead payload is reused; only legacy
        rows without one draft on the fly. Redelivered leads are added
        to ``result.outcomes``.
        """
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
            draft = lead.outreach_draft or await self._draft(lead)
            outcome = LeadOutcome(
                domain=domain,
                company=lead.company.name or "",
                platform=lead.company.platform.value,
                score=lead.qualification.score,
                status=lead.status.value,
                qualified=True,
                contact_email=lead.company.contact_email or "",
            )
            try:
                record_id = await self._crm.push(lead, draft)
                await self._repo.mark_crm_pushed(domain, record_id)
                pushed += 1
                result.outcomes.append(outcome.model_copy(update={"crm_record_id": record_id}))
            except (CRMError, StorageError) as e:
                result.errors.append(f"crm-retry {domain}: {e}")
                result.outcomes.append(
                    outcome.model_copy(update={"error": f"crm-retry {domain}: {e}"})
                )
        logger.info("crm_outbox_done", extra={"pushed": pushed, "total": len(pending)})
        return pushed

    async def _finish(self, result: RunResult, started: datetime) -> RunResult:
        """Stamp duration, write the report artifact, notify, log the summary."""
        result.duration_seconds = round((utcnow() - started).total_seconds(), 3)
        if self._reporter is not None:
            try:
                result.report_path = str(self._reporter.path_for(result.run_id))
                self._reporter.write(result)
            except OSError as e:
                # Best-effort artifact: a failing report write must not
                # fail a successful pipeline run (ADR-010). The path is
                # cleared so report_path never points to a missing file.
                result.report_path = ""
                logger.warning(
                    "report_write_failed",
                    extra={"run_id": result.run_id, "err": str(e)[:200]},
                )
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
        if self._notifier is not None:
            await self._notifier.notify(result)
        return result
