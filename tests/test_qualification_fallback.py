"""FallbackQualifier tests: an LLM failure degrades to heuristic, visibly.

The lead must survive a provider failure (no drop from the run), and
the verdict must be marked as heuristic so it is never mistaken for
an LLM one (ADR-004 honesty).
"""

from __future__ import annotations

from src.contracts import EnrichedCompany, LeadQualification, Qualifier
from src.exceptions import QualificationError
from src.qualification.fallback import FallbackQualifier
from src.qualification.heuristic import HeuristicQualifier

from tests.conftest import make_enriched, make_qualification


class FailingQualifier:
    """Primary qualifier that always dies like a broken provider."""

    async def qualify(self, company: EnrichedCompany) -> LeadQualification:
        raise QualificationError(
            f"LLM call failed for {company.candidate.domain}: ValueError: empty completion content"
        )


class StubQualifier:
    """Primary/fallback stub returning a fixed verdict."""

    def __init__(self, result: LeadQualification) -> None:
        self.result = result
        self.calls = 0

    async def qualify(self, company: EnrichedCompany) -> LeadQualification:
        self.calls += 1
        return self.result


class TestFallbackQualifier:
    async def test_primary_success_passes_through_untouched(self) -> None:
        verdict = make_qualification()
        primary = StubQualifier(verdict)
        qualifier: Qualifier = FallbackQualifier(primary, HeuristicQualifier())
        result = await qualifier.qualify(make_enriched())
        assert result == verdict
        assert result.missing_information == ["employee count is not public"]
        assert primary.calls == 1

    async def test_primary_failure_falls_back_to_heuristic(self) -> None:
        qualifier = FallbackQualifier(FailingQualifier(), HeuristicQualifier())
        result = await qualifier.qualify(make_enriched())
        # the heuristic verdict for the default fixture: platform 35 +
        # name 5 + contact page 10 + chat widget 10 + catalog 10 +
        # e-commerce keywords 10 = 80, with real evidence
        assert result.is_qualified is True
        assert result.score == 80
        assert result.evidence, "heuristic must build evidence from real signals"

    async def test_fallback_verdict_is_marked_with_provenance(self) -> None:
        qualifier = FallbackQualifier(FailingQualifier(), HeuristicQualifier())
        result = await qualifier.qualify(make_enriched())
        note = result.missing_information[0]
        assert note.startswith("LLM qualification unavailable")
        assert "deterministic heuristic score applied" in note
        assert "empty completion content" in note

    async def test_missing_information_stays_within_schema_cap(self) -> None:
        verdict = make_qualification(
            missing=[f"unknown {index}" for index in range(10)]  # already at the cap
        )
        qualifier = FallbackQualifier(FailingQualifier(), StubQualifier(verdict))
        result = await qualifier.qualify(make_enriched())
        assert len(result.missing_information) == 10
        assert result.missing_information[0].startswith("LLM qualification unavailable")
        # the schema cap (contracts.LeadQualification) is not exceeded
        assert len(result.missing_information) <= 10
