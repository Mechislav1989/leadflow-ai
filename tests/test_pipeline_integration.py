"""Pipeline integration tests: real discovery/enrichment/verification/storage,
fake qualifier/outreach and CRM (network mocked with respx)."""

from __future__ import annotations

from pathlib import Path
from types import ModuleType

import httpx
import respx
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker
from src.contracts import EnrichedCompany, LeadQualification
from src.discovery.service import MultiSourceDiscovery
from src.enrichment.service import EnricherImpl
from src.exceptions import QualificationError
from src.pipeline.orchestrator import PipelineOrchestrator
from src.resilience import RetryPolicy
from src.storage.repository import SqlLeadRepository
from src.verification.service import VerifierImpl

from tests.conftest import (
    FakeCRM,
    FakeOutreach,
    FakeQualifier,
    make_qualification,
    make_verified_lead,
    read_fixture,
)


def write_seeds(tmp_path: Path, domains: list[str]) -> str:
    """Create a seed file with one URL per domain."""
    path = tmp_path / "seeds.txt"
    path.write_text("\n".join(f"https://{domain}" for domain in domains) + "\n", encoding="utf-8")
    return str(path)


def mock_full_site(respx_router: ModuleType, host: str) -> None:
    """Mock all pages of a site with the Shopify fixture."""
    for path, payload in (
        ("/", read_fixture("shopify.html")),
        ("/about", "<html><body>about</body></html>"),
        ("/contact", "<html><body>contact</body></html>"),
        ("/products.json?limit=250", 404),
    ):
        respx_router.get(url=f"https://{host}{path}").mock(
            return_value=httpx.Response(200, text=payload)
            if not isinstance(payload, int)
            else httpx.Response(payload)
        )
    # robots.txt and any other path -> 404 (allowed)
    respx_router.get(url__startswith=f"https://{host}/").mock(return_value=httpx.Response(404))


def build_pipeline(
    seeds_path: str,
    qualifier_results: dict[str, LeadQualification],
    session_factory: async_sessionmaker[AsyncSession],
    crm: FakeCRM,
    client: httpx.AsyncClient,
    outreach: FakeOutreach | None = None,
) -> tuple[PipelineOrchestrator, FakeQualifier]:
    """Assemble the pipeline with real modules + fakes for LLM/CRM."""
    enricher = EnricherImpl(client, retry_policy=RetryPolicy(initial_wait=0.0, max_wait=0.0))
    repo = SqlLeadRepository(session_factory)
    qualifier = FakeQualifier(results=qualifier_results)
    return (
        PipelineOrchestrator(
            discovery=MultiSourceDiscovery(seeds_path),
            enricher=enricher,
            qualifier=qualifier,
            qualifier_name="fake",
            verifier=VerifierImpl(repo),
            repo=repo,
            crm=crm,
            crm_backend="fake",
            outreach=outreach if outreach is not None else FakeOutreach(),
        ),
        qualifier,
    )


class TestFullPipeline:
    @respx.mock
    async def test_statuses_distribute_correctly(
        self,
        tmp_path: Path,
        http_client: httpx.AsyncClient,
        session_factory: async_sessionmaker[AsyncSession],
    ) -> None:
        for host in ("a.com", "b.com", "c.com"):
            mock_full_site(respx, host)
        results = {
            "a.com": make_qualification(
                is_qualified=True, score=80, evidence_urls=["https://a.com/"]
            ),
            # evidence from a page we never fetched -> SOFT rule now
            # (benign URL mismatch cannot be told from a paraphrase) ->
            # NEEDS_REVIEW, saved but not pushed
            "b.com": make_qualification(
                is_qualified=True, score=80, evidence_urls=["https://elsewhere.com/x"]
            ),
            # qualified without evidence -> hard rule -> REJECTED
            "c.com": make_qualification(is_qualified=True, score=80, evidence_urls=[]),
        }
        crm = FakeCRM()
        outreach = FakeOutreach()
        pipeline, _ = build_pipeline(
            write_seeds(tmp_path, ["a.com", "b.com", "c.com"]),
            results,
            session_factory,
            crm,
            http_client,
            outreach,
        )

        result = await pipeline.run(limit=10)

        assert result.candidates == 3
        assert result.enriched == 3
        assert result.qualified == 1
        assert result.needs_review == 1
        assert result.rejected == 1
        assert result.saved == 2
        assert result.pushed == 1
        assert result.errors == []
        assert crm.pushed == ["a.com"]
        # the outreach draft reached the CRM together with the lead
        assert outreach.calls == ["a.com"]
        assert crm.drafts["a.com"] is not None

        repo = SqlLeadRepository(session_factory)
        assert await repo.exists_by_domain("a.com") is True
        assert await repo.exists_by_domain("b.com") is True  # saved as needs_review
        assert await repo.exists_by_domain("c.com") is False

    @respx.mock
    async def test_dry_run_writes_nothing(
        self,
        tmp_path: Path,
        http_client: httpx.AsyncClient,
        session_factory: async_sessionmaker[AsyncSession],
    ) -> None:
        mock_full_site(respx, "a.com")
        crm = FakeCRM()
        pipeline, _ = build_pipeline(
            write_seeds(tmp_path, ["a.com"]),
            {
                "a.com": make_qualification(
                    is_qualified=True, score=80, evidence_urls=["https://a.com/"]
                )
            },
            session_factory,
            crm,
            http_client,
        )

        result = await pipeline.run(limit=10, dry_run=True)

        assert result.qualified == 1
        assert result.saved == 0
        assert result.pushed == 0
        assert crm.pushed == []
        assert await SqlLeadRepository(session_factory).exists_by_domain("a.com") is False

    @respx.mock
    async def test_known_domain_skipped_before_enrichment(
        self,
        tmp_path: Path,
        http_client: httpx.AsyncClient,
        session_factory: async_sessionmaker[AsyncSession],
    ) -> None:
        mock_full_site(respx, "a.com")
        respx.get(url__startswith="https://known.com/").mock(return_value=httpx.Response(200))
        crm = FakeCRM()
        pipeline, qualifier = build_pipeline(
            write_seeds(tmp_path, ["known.com", "a.com"]),
            {
                "a.com": make_qualification(
                    is_qualified=True, score=80, evidence_urls=["https://a.com/"]
                )
            },
            session_factory,
            crm,
            http_client,
        )
        # pre-store the known domain: discovery excludes it BEFORE the
        # limit cut, so the run only sees a.com (ADR-009)
        repo = SqlLeadRepository(session_factory)
        await repo.save(make_verified_lead(domain="known.com"))

        result = await pipeline.run(limit=10)

        assert result.duplicates == 0  # excluded in discovery, not deduped later
        assert result.candidates == 1
        assert result.enriched == 1
        assert qualifier.calls == ["a.com"]  # known.com never qualified
        assert len(result.errors) == 0

    @respx.mock
    async def test_crm_failure_retried_on_next_run(
        self,
        tmp_path: Path,
        http_client: httpx.AsyncClient,
        session_factory: async_sessionmaker[AsyncSession],
    ) -> None:
        mock_full_site(respx, "a.com")
        crm = FakeCRM(fail_domains={"a.com"})
        pipeline, _ = build_pipeline(
            write_seeds(tmp_path, ["a.com"]),
            {
                "a.com": make_qualification(
                    is_qualified=True, score=80, evidence_urls=["https://a.com/"]
                )
            },
            session_factory,
            crm,
            http_client,
        )

        first = await pipeline.run(limit=10)
        # lead saved, CRM push failed -> stays in the outbox
        assert first.saved == 1
        assert first.pushed == 0
        assert len(first.errors) == 1

        # next run: the stored domain is excluded by discovery (no new
        # candidates), but the outbox retry delivers the lead
        crm.fail_domains = set()
        second = await pipeline.run(limit=10)
        assert second.candidates == 0
        assert second.duplicates == 0
        assert second.crm_retried == 1
        assert second.errors == []
        assert crm.pushed == ["a.com"]

    @respx.mock
    async def test_outreach_failure_does_not_lose_the_lead(
        self,
        tmp_path: Path,
        http_client: httpx.AsyncClient,
        session_factory: async_sessionmaker[AsyncSession],
    ) -> None:
        mock_full_site(respx, "a.com")
        crm = FakeCRM()
        outreach = FakeOutreach(fail_domains={"a.com"})
        pipeline, _ = build_pipeline(
            write_seeds(tmp_path, ["a.com"]),
            {
                "a.com": make_qualification(
                    is_qualified=True, score=80, evidence_urls=["https://a.com/"]
                )
            },
            session_factory,
            crm,
            http_client,
            outreach,
        )

        result = await pipeline.run(limit=10)

        assert result.pushed == 1
        assert result.errors == []
        assert crm.pushed == ["a.com"]
        assert crm.drafts["a.com"] is None  # pushed without a draft

    @respx.mock
    async def test_enrichment_error_isolated(
        self,
        tmp_path: Path,
        http_client: httpx.AsyncClient,
        session_factory: async_sessionmaker[AsyncSession],
    ) -> None:
        mock_full_site(respx, "a.com")
        respx.get(url__startswith="https://broken.com").mock(return_value=httpx.Response(500))
        crm = FakeCRM()
        pipeline, _ = build_pipeline(
            write_seeds(tmp_path, ["a.com", "broken.com"]),
            {
                "a.com": make_qualification(
                    is_qualified=True, score=80, evidence_urls=["https://a.com/"]
                )
            },
            session_factory,
            crm,
            http_client,
        )

        result = await pipeline.run(limit=10)

        assert result.candidates == 2
        assert result.enriched == 1
        assert result.qualified == 1
        assert len(result.errors) == 1
        assert "broken.com" in result.errors[0]
        assert crm.pushed == ["a.com"]

    @respx.mock
    async def test_qualification_error_isolated(
        self,
        tmp_path: Path,
        http_client: httpx.AsyncClient,
        session_factory: async_sessionmaker[AsyncSession],
    ) -> None:
        mock_full_site(respx, "a.com")
        mock_full_site(respx, "broken.com")

        class ExplodingQualifier(FakeQualifier):
            async def qualify(self, company: EnrichedCompany) -> LeadQualification:
                if company.candidate.domain == "broken.com":
                    raise QualificationError("LLM failed")
                return await super().qualify(company)

        enricher = EnricherImpl(
            http_client, retry_policy=RetryPolicy(initial_wait=0.0, max_wait=0.0)
        )
        repo = SqlLeadRepository(session_factory)
        crm = FakeCRM()
        qualifier = ExplodingQualifier(
            default=make_qualification(
                is_qualified=True, score=80, evidence_urls=["https://a.com/"]
            )
        )
        pipeline = PipelineOrchestrator(
            discovery=MultiSourceDiscovery(write_seeds(tmp_path, ["a.com", "broken.com"])),
            enricher=enricher,
            qualifier=qualifier,
            qualifier_name="fake",
            verifier=VerifierImpl(repo),
            repo=repo,
            crm=crm,
            crm_backend="fake",
            outreach=FakeOutreach(),
        )

        result = await pipeline.run(limit=10)

        assert result.qualified == 1
        assert len(result.errors) == 1
        assert "qualify broken.com" in result.errors[0]

    async def test_discovery_error_returns_early(
        self,
        tmp_path: Path,
        http_client: httpx.AsyncClient,
        session_factory: async_sessionmaker[AsyncSession],
    ) -> None:
        crm = FakeCRM()
        pipeline, _ = build_pipeline(
            str(tmp_path / "missing.txt"),
            {},
            session_factory,
            crm,
            http_client,
        )
        result = await pipeline.run(limit=10)
        assert result.candidates == 0
        assert len(result.errors) == 1
        assert result.errors[0].startswith("discovery:")
        assert result.duration_seconds >= 0.0
