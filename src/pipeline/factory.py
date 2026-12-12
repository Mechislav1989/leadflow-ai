"""Factory: assembles the pipeline from settings (provider selection, fail-fast config)."""

from __future__ import annotations

import httpx
import openai
from pyairtable import Api
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from src.config import Settings
from src.contracts import (
    CRMClient,
    DiscoveryProvider,
    Enricher,
    LeadRepository,
    Qualifier,
    Verifier,
)
from src.crm.airtable_client import AirtableCRMClient
from src.crm.local_client import LocalFileCRM
from src.discovery.search import DuckDuckGoSearch
from src.discovery.service import SeedDiscovery
from src.enrichment.service import EnricherImpl
from src.exceptions import ConfigError
from src.pipeline.orchestrator import PipelineOrchestrator
from src.qualification.heuristic import HeuristicQualifier
from src.qualification.service import LLMQualifier
from src.storage.repository import SqlLeadRepository
from src.verification.service import VerifierImpl


def build_qualifier(settings: Settings, llm_client: openai.AsyncOpenAI) -> tuple[Qualifier, str]:
    """Select the qualification provider (openai or heuristic)."""
    if settings.llm_provider == "openai":
        if not settings.openai_api_key:
            raise ConfigError("LLM_PROVIDER=openai requires OPENAI_API_KEY")
        model = settings.llm_model

        async def completion(prompt: str) -> str:
            response = await llm_client.chat.completions.create(
                model=model,
                messages=[{"role": "user", "content": prompt}],
                response_format={"type": "json_object"},
                temperature=0.0,
            )
            content = response.choices[0].message.content or ""
            if not content.strip():
                raise ValueError("empty completion content")
            return content

        return LLMQualifier(completion, model), f"openai:{model}"
    return HeuristicQualifier(), "heuristic"


def build_crm(settings: Settings) -> tuple[CRMClient, str]:
    """Select the CRM backend (Airtable or local JSONL fallback)."""
    if settings.airtable_enabled:
        table = Api(settings.airtable_api_key).table(
            settings.airtable_base_id, settings.airtable_table
        )
        return AirtableCRMClient(table), "airtable"
    return LocalFileCRM(settings.local_crm_path), "local-file"


def build_orchestrator(
    settings: Settings,
    http_client: httpx.AsyncClient,
    session_factory: async_sessionmaker[AsyncSession],
    llm_client: openai.AsyncOpenAI,
) -> PipelineOrchestrator:
    """Wire all pipeline dependencies according to settings."""
    search = (
        DuckDuckGoSearch(http_client, settings.discovery_search_query)
        if settings.discovery_search
        else None
    )
    discovery: DiscoveryProvider = SeedDiscovery(settings.seeds_path, search=search)
    enricher: Enricher = EnricherImpl(
        http_client,
        concurrency=settings.enrich_concurrency,
        max_bytes=settings.enrich_max_bytes,
        retry_attempts=settings.enrich_retry_attempts,
    )
    qualifier, qualifier_name = build_qualifier(settings, llm_client)
    repo: LeadRepository = SqlLeadRepository(session_factory)
    verifier: Verifier = VerifierImpl(repo)
    crm, crm_backend = build_crm(settings)
    return PipelineOrchestrator(
        discovery=discovery,
        enricher=enricher,
        qualifier=qualifier,
        qualifier_name=qualifier_name,
        verifier=verifier,
        repo=repo,
        crm=crm,
        crm_backend=crm_backend,
    )
