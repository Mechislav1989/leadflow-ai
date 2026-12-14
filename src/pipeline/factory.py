"""Factory: assembles the pipeline from settings (provider selection, fail-fast config)."""

from __future__ import annotations

import httpx
import openai
from openai.types.chat import ChatCompletionMessageParam, completion_create_params
from pyairtable import Api
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from src.config import Settings
from src.contracts import (
    CRMClient,
    DiscoveryProvider,
    Enricher,
    LeadRepository,
    LLMCompletionFn,
    OutreachWriter,
    Qualifier,
    Verifier,
)
from src.crm.airtable_client import AirtableCRMClient
from src.crm.local_client import LocalFileCRM
from src.discovery.search import DuckDuckGoSearch
from src.discovery.service import MultiSourceDiscovery
from src.enrichment.robots import RobotGuard
from src.enrichment.service import EnricherImpl
from src.exceptions import ConfigError
from src.outreach.service import LLMOutreachWriter, TemplateOutreachWriter
from src.pipeline.orchestrator import PipelineOrchestrator
from src.qualification.heuristic import HeuristicQualifier
from src.qualification.service import LLMQualifier
from src.resilience import call_with_retry
from src.storage.repository import SqlLeadRepository
from src.verification.service import VerifierImpl


def build_llm_completion(
    settings: Settings, llm_client: openai.AsyncOpenAI
) -> LLMCompletionFn | None:
    """Build the shared LLM completion function (None in heuristic mode).

    One LLM component serves both qualification and outreach (ADR-002):
    same client, same model, same JSON-mode contract. Calls go through
    OpenRouter (ADR-008) and are retried with backoff + full jitter on
    transient provider errors (429 / 5xx / network); invalid JSON is
    retried separately inside the qualifier and outreach writer.
    """
    if settings.llm_provider != "openrouter":
        return None
    if not settings.openrouter_api_key:
        raise ConfigError("LLM_PROVIDER=openrouter requires OPENROUTER_API_KEY")
    model = settings.llm_model
    policy = settings.retry_policy
    json_mode = settings.llm_json_mode

    async def completion(prompt: str) -> str:
        async def request() -> str:
            response_format: completion_create_params.ResponseFormat | openai.Omit = (
                {"type": "json_object"} if json_mode else openai.omit
            )
            messages: list[ChatCompletionMessageParam] = [{"role": "user", "content": prompt}]
            response = await llm_client.chat.completions.create(
                model=model,
                messages=messages,
                response_format=response_format,
                temperature=0.0,
            )
            content = response.choices[0].message.content or ""
            if not content.strip():
                raise ValueError("empty completion content")
            return content

        return await call_with_retry(request, policy=policy, label=f"llm:{model}")

    return completion


def build_qualifier(
    settings: Settings, completion: LLMCompletionFn | None
) -> tuple[Qualifier, str]:
    """Select the qualification provider (openrouter or heuristic)."""
    if completion is not None:
        return (
            LLMQualifier(completion, settings.llm_model),
            f"openrouter:{settings.llm_model}",
        )
    return HeuristicQualifier(), "heuristic"


def build_outreach(
    settings: Settings, completion: LLMCompletionFn | None
) -> tuple[OutreachWriter, str]:
    """Select the outreach writer (openrouter or template)."""
    if completion is not None:
        return (
            LLMOutreachWriter(completion, settings.llm_model),
            f"openrouter:{settings.llm_model}",
        )
    return TemplateOutreachWriter(), "template"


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
    completion = build_llm_completion(settings, llm_client)
    search = (
        DuckDuckGoSearch(
            http_client,
            settings.discovery_search_queries,
            retry_policy=settings.retry_policy,
        )
        if settings.discovery_search
        else None
    )
    discovery: DiscoveryProvider = MultiSourceDiscovery(settings.seeds_path, search=search)
    enricher: Enricher = EnricherImpl(
        http_client,
        robots=RobotGuard(http_client),
        concurrency=settings.enrich_concurrency,
        max_bytes=settings.enrich_max_bytes,
        retry_policy=settings.retry_policy,
    )
    qualifier, qualifier_name = build_qualifier(settings, completion)
    outreach, _ = build_outreach(settings, completion)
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
        outreach=outreach,
        concurrency=settings.pipeline_concurrency,
    )
