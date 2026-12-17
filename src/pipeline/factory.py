"""Factory: assembles the pipeline from settings (provider selection, fail-fast config)."""

from __future__ import annotations

from datetime import timedelta

import httpx
import openai
from openai.types.chat import ChatCompletionMessageParam, completion_create_params
from pyairtable import Api
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from src.config import Settings
from src.contracts import (
    CRMClient,
    DiscoveryProvider,
    DomainAttemptStore,
    Enricher,
    LeadRepository,
    LLMCompletionFn,
    OutreachWriter,
    Qualifier,
    Verifier,
    WebSearchProvider,
)
from src.crm.airtable_client import AirtableCRMClient
from src.crm.local_client import LocalFileCRM
from src.discovery.search import DuckDuckGoSearch
from src.discovery.serper import SerperSearch
from src.discovery.service import MultiSourceDiscovery
from src.enrichment.robots import RobotGuard
from src.enrichment.service import EnricherImpl
from src.logging_conf import get_logger
from src.outreach.service import (
    FallbackOutreachWriter,
    LLMOutreachWriter,
    TemplateOutreachWriter,
)
from src.pipeline.notify import RunNotifier, SlackNotifier
from src.pipeline.orchestrator import PipelineOrchestrator
from src.pipeline.report import JsonFileReporter, RunReporter
from src.qualification.fallback import FallbackQualifier
from src.qualification.heuristic import HeuristicQualifier
from src.qualification.service import LLMQualifier
from src.resilience import call_with_retry
from src.storage.repository import SqlDomainAttemptStore, SqlLeadRepository
from src.verification.service import VerifierImpl

logger = get_logger(__name__)


def build_llm_completion(
    settings: Settings, llm_client: openai.AsyncOpenAI
) -> LLMCompletionFn | None:
    """Build the shared LLM completion function (None in heuristic mode).

    One LLM component serves both qualification and outreach:
    same client, same model, same JSON-mode contract. Calls go through
    OpenRouter (ADR-008) and are retried with backoff + full jitter on
    transient provider errors (429 / 5xx / network); invalid JSON is
    retried separately inside the qualifier and outreach writer.

    Graceful degradation (ADR-004): ``LLM_PROVIDER=openrouter`` without
    an API key does NOT crash the app — a loud warning is logged and
    None is returned, so the deterministic heuristic qualifier and the
    template outreach writer take over (less accurate, but the
    pipeline keeps producing leads).
    """
    if settings.llm_provider != "openrouter":
        return None
    if not settings.openrouter_api_key:
        logger.warning(
            "llm_fallback_to_heuristic",
            extra={
                "provider": "openrouter",
                "err": "OPENROUTER_API_KEY is not set; qualification falls "
                "back to the heuristic provider (less accurate) and outreach "
                "to the deterministic template",
            },
        )
        return None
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
    """Select the qualification provider (openrouter or heuristic).

    In LLM mode the deterministic heuristic is wired as a per-candidate
    fallback (same pattern as the outreach writer): a provider
    that dies mid-run (empty completion, exhausted retries) degrades
    the score quality for the affected candidates, but the run keeps
    them — no lead is dropped just because the provider hiccupped.
    """
    if completion is not None:
        primary: Qualifier = LLMQualifier(completion, settings.llm_model)
        fallback: Qualifier = HeuristicQualifier()
        return FallbackQualifier(primary, fallback), f"openrouter:{settings.llm_model}"
    return HeuristicQualifier(), "heuristic"


def build_outreach(
    settings: Settings, completion: LLMCompletionFn | None
) -> tuple[OutreachWriter, str]:
    """Select the outreach writer (openrouter or template).

    In LLM mode the deterministic template is wired as a fallback:
    a dead provider (no credits, wrong model id) degrades
    the draft quality but never blocks the CRM push.
    """
    if completion is not None:
        primary: OutreachWriter = LLMOutreachWriter(completion, settings.llm_model)
        fallback: OutreachWriter = TemplateOutreachWriter()
        return FallbackOutreachWriter(primary, fallback), f"openrouter:{settings.llm_model}"
    return TemplateOutreachWriter(), "template"


def build_crm(settings: Settings) -> tuple[CRMClient, str]:
    """Select the CRM backend (Airtable or local JSONL fallback)."""
    if settings.airtable_enabled:
        table = Api(settings.airtable_api_key).table(
            settings.airtable_base_id, settings.airtable_table
        )
        return AirtableCRMClient(table), "airtable"
    return LocalFileCRM(settings.local_crm_path), "local-file"


def build_search(settings: Settings, http_client: httpx.AsyncClient) -> WebSearchProvider | None:
    """Select the search backend (None when search is disabled).

    - ``duckduckgo`` (default): free HTML endpoint, works from
    residential IPs but is often captcha'd/blocked from servers;
    - ``serper``: real Google SERP API (free tier, needs a key from
    https://serper.dev). A missing key degrades loudly to DuckDuckGo
    instead of crashing.

    Both misconfiguration traps are surfaced at startup:
    a key without the provider switch, and a provider switch without
    the key, log a warning naming the env var to fix.
    """
    if not settings.discovery_search:
        return None
    if settings.discovery_search_provider == "serper":
        if not settings.serper_api_key:
            logger.warning(
                "search_fallback_to_duckduckgo",
                extra={
                    "provider": "serper",
                    "err": "SERPER_API_KEY is not set; falling back to the "
                    "DuckDuckGo HTML endpoint",
                },
            )
        else:
            return SerperSearch(
                http_client,
                settings.serper_api_key,
                settings.discovery_search_queries,
                base_url=settings.serper_base_url,
                retry_policy=settings.retry_policy,
            )
    elif settings.serper_api_key:
        logger.warning(
            "serper_key_ignored",
            extra={
                "provider": "duckduckgo",
                "err": "SERPER_API_KEY is set but DISCOVERY_SEARCH_PROVIDER "
                "is not 'serper'; the key is ignored and DuckDuckGo is used. "
                "Set DISCOVERY_SEARCH_PROVIDER=serper to use the key",
            },
        )
    return DuckDuckGoSearch(
        http_client,
        settings.discovery_search_queries,
        retry_policy=settings.retry_policy,
    )


def build_orchestrator(
    settings: Settings,
    http_client: httpx.AsyncClient,
    session_factory: async_sessionmaker[AsyncSession],
    llm_client: openai.AsyncOpenAI,
) -> PipelineOrchestrator:
    """Wire all pipeline dependencies according to settings."""
    completion = build_llm_completion(settings, llm_client)
    search = build_search(settings, http_client)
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
    attempts: DomainAttemptStore = SqlDomainAttemptStore(session_factory)
    crm, crm_backend = build_crm(settings)
    reporter: RunReporter = JsonFileReporter(settings.reports_dir)
    notifier: RunNotifier | None = None
    if settings.slack_webhook_url:
        notifier = SlackNotifier(http_client, settings.slack_webhook_url)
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
        attempts=attempts,
        cooldown=timedelta(days=settings.discovery_cooldown_days),
        concurrency=settings.pipeline_concurrency,
        reporter=reporter,
        notifier=notifier,
    )
