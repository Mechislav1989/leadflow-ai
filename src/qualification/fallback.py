from __future__ import annotations

from src.contracts import EnrichedCompany, LeadQualification, Qualifier
from src.exceptions import QualificationError
from src.logging_conf import get_logger

logger = get_logger(__name__)

#: Hard cap mirrored from contracts.LeadQualification.missing_information.
_MAX_MISSING_ITEMS = 10


class FallbackQualifier:
    """Qualifier decorator: primary provider, heuristic on its failure."""

    def __init__(self, primary: Qualifier, fallback: Qualifier) -> None:
        self._primary = primary
        self._fallback = fallback

    async def qualify(self, company: EnrichedCompany) -> LeadQualification:
        """Score via the primary qualifier; on QualificationError — heuristic.

        A provider failure must cost accuracy, not the lead: the
        fallback keeps the candidate in the run with a deterministic
        score and an explicit provenance note.
        """
        try:
            return await self._primary.qualify(company)
        except QualificationError as e:
            # ``as e`` is deleted at the end of the block — capture the
            # note text here, not after the fallback call below.
            note = (
                "LLM qualification unavailable "
                f"({str(e)[:120]}); deterministic heuristic score applied"
            )
            logger.warning(
                "qualification_fallback_to_heuristic",
                extra={"domain": company.candidate.domain, "err": str(e)[:200]},
            )
        result = await self._fallback.qualify(company)
        return result.model_copy(
            update={"missing_information": [note, *result.missing_information][:_MAX_MISSING_ITEMS]}
        )
