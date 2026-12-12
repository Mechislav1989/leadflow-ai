"""Verifier implementation: rules + duplicate check via repository."""

from __future__ import annotations

from src.contracts import (
    EnrichedCompany,
    LeadQualification,
    LeadRepository,
    VerificationStatus,
    VerifiedLead,
    utcnow,
)
from src.exceptions import StorageError, VerificationError
from src.logging_conf import get_logger
from src.verification.rules import HARD_RULES, SOFT_RULES

logger = get_logger(__name__)


class VerifierImpl:
    """Runs hard/soft rules and the duplicate check, assigns a status.

    hard violations -> REJECTED, soft -> NEEDS_REVIEW, clean -> PASSED.
    """

    def __init__(self, repo: LeadRepository) -> None:
        self._repo = repo

    async def verify(
        self, company: EnrichedCompany, qualification: LeadQualification
    ) -> VerifiedLead:
        """Check a qualification result against the rule set."""
        hard_errors = [
            message for rule in HARD_RULES if (message := rule(company, qualification)) is not None
        ]
        soft_warnings = [
            message for rule in SOFT_RULES if (message := rule(company, qualification)) is not None
        ]

        try:
            if await self._repo.exists_by_domain(company.candidate.domain):
                hard_errors.append(f"Duplicate domain: {company.candidate.domain}")
        except StorageError as e:
            raise VerificationError(
                f"duplicate check failed for {company.candidate.domain}: {e}"
            ) from e

        if hard_errors:
            status = VerificationStatus.REJECTED
        elif soft_warnings:
            status = VerificationStatus.NEEDS_REVIEW
        else:
            status = VerificationStatus.PASSED

        lead = VerifiedLead(
            company=company,
            qualification=qualification,
            status=status,
            rejection_reasons=hard_errors + soft_warnings,
            verified_at=utcnow(),
        )
        logger.info(
            "verify_done",
            extra={"domain": company.candidate.domain, "status": status.value},
        )
        return lead
