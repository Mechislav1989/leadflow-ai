"""PipelineOrchestrator: discovery -> enrichment -> qualification -> verification -> storage -> CRM.

Error isolation: one broken candidate never kills the run.
"""

from __future__ import annotations

from datetime import datetime
from uuid import uuid4

from pydantic import BaseModel, Field

from src.contracts import (
    CRMClient,
    DiscoveryProvider,
    Enricher,
    LeadRepository,
    Qualifier,
    VerificationStatus,
    Verifier,
    utcnow,
)
from src.exceptions import (
    CRMError,
    DiscoveryError,
    EnrichmentError,
    QualificationError,
    StorageError,
    VerificationError,
)
from src.logging_conf import get_logger

logger = get_logger(__name__)


class RunResult(BaseModel):
    """Counters of one pipeline run (semantics: docs/contracts.md §4)."""

    run_id: str
    qualifier: str
    crm_backend: str
    dry_run: bool
    candidates: int = 0
    enriched: int = 0
    qualified: int = 0
    needs_review: int = 0
    rejected: int = 0
    not_qualified: int = 0
    saved: int = 0
    pushed: int = 0
    errors: list[str] = Field(default_factory=list)
    duration_seconds: float = 0.0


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
    ) -> None:
        self._discovery = discovery
        self._enricher = enricher
        self._qualifier = qualifier
        self._verifier = verifier
        self._repo = repo
        self._crm = crm
        self._qualifier_name = qualifier_name
        self._crm_backend = crm_backend

    @property
    def repo(self) -> LeadRepository:
        """Repository used for dedup checks (exposed for read paths)."""
        return self._repo

    async def run(self, limit: int = 10, dry_run: bool = False) -> RunResult:
        """Run the whole pipeline once."""
        started = utcnow()
        result = RunResult(
            run_id=uuid4().hex[:12],
            qualifier=self._qualifier_name,
            crm_backend=self._crm_backend,
            dry_run=dry_run,
        )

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

        for candidate in candidates:
            domain = candidate.domain
            try:
                company = await self._enricher.enrich(candidate)
            except EnrichmentError as e:
                result.errors.append(f"enrich {domain}: {e}")
                continue
            result.enriched += 1

            try:
                qualification = await self._qualifier.qualify(company)
            except QualificationError as e:
                result.errors.append(f"qualify {domain}: {e}")
                continue

            try:
                lead = await self._verifier.verify(company, qualification)
            except VerificationError as e:
                result.errors.append(f"verify {domain}: {e}")
                continue

            if lead.status is VerificationStatus.REJECTED:
                result.rejected += 1
                logger.info(
                    "lead_rejected", extra={"domain": domain, "reasons": lead.rejection_reasons}
                )
                continue
            if lead.status is VerificationStatus.NEEDS_REVIEW:
                result.needs_review += 1
            elif lead.qualification.is_qualified:
                result.qualified += 1
            else:
                result.not_qualified += 1

            if dry_run:
                continue

            try:
                await self._repo.save(lead)
                result.saved += 1
            except StorageError as e:
                result.errors.append(f"save {domain}: {e}")
                continue

            if lead.status is VerificationStatus.PASSED and lead.qualification.is_qualified:
                try:
                    await self._crm.push(lead)
                    result.pushed += 1
                except CRMError as e:
                    result.errors.append(f"crm {domain}: {e}")

        return self._finish(result, started)

    def _finish(self, result: RunResult, started: datetime) -> RunResult:
        """Stamp duration and log the summary."""
        result.duration_seconds = round((utcnow() - started).total_seconds(), 3)
        logger.info(
            "pipeline_done",
            extra={
                "run_id": result.run_id,
                "candidates": result.candidates,
                "enriched": result.enriched,
                "qualified": result.qualified,
                "pushed": result.pushed,
                "errors": len(result.errors),
            },
        )
        return result
