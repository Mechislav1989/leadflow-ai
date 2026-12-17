"""Application settings loaded from environment / .env"""

from __future__ import annotations

import json
from functools import lru_cache
from typing import Annotated, Literal

from apscheduler.triggers.cron import CronTrigger
from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict

from src.resilience import RetryPolicy

# Default search queries covering the ICP (small e-commerce, UA/PL).
# Kept in code so a fresh clone finds leads with zero manual input;
# override with DISCOVERY_SEARCH_QUERIES (JSON list or 'q1|q2' string).
DEFAULT_SEARCH_QUERIES: list[str] = [
    "косметика інтернет магазин Україна",
    "одяг жіночий інтернет магазин купити",
    "краватка подарунок купити Україна",
    "biżuteria sklep internetowy",
    "kurtka zimowa sklep online",
    "meble sypialnia sklep internetowy"
]


class Settings(BaseSettings):
    """All runtime knobs. Secrets must come from env / .env, never from code."""

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    # --- storage ---
    database_url: str = "sqlite+aiosqlite:///./data/leadflow.db"
    seeds_path: str = "data/seed_urls.txt"

    # --- discovery ---
    discovery_search: bool = True
    # Search backend: duckduckgo works from residential IPs but is often
    # captcha'd/blocked from server IPs; serper.dev is a real Google API
    # with a free tier (needs SERPER_API_KEY).
    discovery_search_provider: Literal["duckduckgo", "serper"] = "duckduckgo"
    serper_api_key: str = ""
    serper_base_url: str = "https://google.serper.dev"
    # NoDecode: the env source must NOT json-decode this field — the
    # validator below accepts both a JSON array and a 'q1|q2' string.
    discovery_search_queries: Annotated[list[str], NoDecode] = Field(
        default_factory=lambda: list(DEFAULT_SEARCH_QUERIES)
    )
    # Domains with a negative outcome (rejected / not qualified /
    # unreachable) are skipped for this many days before being retried
    # — they stop occupying every daily run.
    discovery_cooldown_days: int = Field(default=7, ge=0, le=90)

    @field_validator("discovery_search_queries", mode="before")
    @classmethod
    def _parse_queries(cls, v: object) -> object:
        """Accept a JSON array (env) or a 'q1|q2' pipe-separated string (.env)."""
        if isinstance(v, str):
            text = v.strip()
            if not text:
                # empty env var (e.g. docker-compose default) -> built-in defaults
                return list(DEFAULT_SEARCH_QUERIES)
            if text.startswith("["):
                return json.loads(text)
            return [query.strip() for query in text.split("|") if query.strip()]
        return v

    # --- LLM (OpenRouter;) ---
    # openrouter = real LLM scoring via OpenRouter; heuristic = offline demo.
    # OpenRouter is OpenAI-compatible, so the openai SDK is used as the
    # transport with a swapped base_url.
    llm_provider: Literal["openrouter", "heuristic"] = "heuristic"
    openrouter_api_key: str = ""
    openrouter_base_url: str = "https://openrouter.ai/api/v1"
    # OpenRouter model ids are "vendor/model", e.g. openai/gpt-4o-mini
    llm_model: str = "openai/gpt-4o-mini"
    # Attribution headers recommended by OpenRouter (optional).
    openrouter_app_url: str = ""
    openrouter_app_title: str = "LeadFlow AI"
    # response_format=json_object is not supported by every OpenRouter
    # model; set False to send plain requests.
    llm_json_mode: bool = True

    # --- CRM ---
    airtable_api_key: str = ""
    airtable_base_id: str = ""
    airtable_table: str = "Leads"
    local_crm_path: str = "data/leads.jsonl"

    # --- HTTP ---
    http_timeout_seconds: float = Field(default=15.0, gt=0)
    enrich_concurrency: int = Field(default=3, ge=1, le=10)
    enrich_max_bytes: int = Field(default=2_000_000, ge=1024)
    # Shared retry policy: exponential backoff + full jitter.
    # Applies to page fetches, DuckDuckGo search and OpenRouter LLM calls.
    http_retry_attempts: int = Field(default=3, ge=1, le=5)
    http_retry_initial_wait: float = Field(default=1.0, ge=0)
    http_retry_max_wait: float = Field(default=10.0, ge=0)

    # --- pipeline / scheduler ---
    pipeline_limit: int = Field(default=10, ge=1, le=100)
    pipeline_cron: str = "0 6 * * *"
    scheduler_enabled: bool = True
    # Parallel candidates per run (shared semaphore in the orchestrator;
    # each candidate still fetches its pages through one client).
    pipeline_concurrency: int = Field(default=3, ge=1, le=10)

    # --- misc ---
    log_level: str = "INFO"

    # --- run artifacts / notifications ---
    # Every run writes a JSON report to <reports_dir>/<run_id>.json.
    reports_dir: str = "data/reports"
    # Optional Slack Incoming Webhook: the app itself posts a run
    # summary (for runs NOT triggered through n8n — the n8n workflow
    # formats its own message; enable only one side).
    slack_webhook_url: str = ""

    @field_validator("pipeline_cron")
    @classmethod
    def _validate_pipeline_cron(cls, v: str) -> str:
        """Fail fast with a clear message instead of a cryptic APScheduler one.

        Without this check a misconfigured PIPELINE_CRON (e.g. '0 */3' —
        two fields) surfaces as 'Wrong number of fields; got 2, expected 5'
        deep inside the app lifespan; here it names the env var and the
        expected format at startup.
        """
        try:
            CronTrigger.from_crontab(v, timezone="UTC")
        except ValueError as e:
            raise ValueError(
                "PIPELINE_CRON must be a valid 5-field crontab "
                "'minute hour day-of-month month day-of-week' in UTC. "
                f"Got: {v!r} ({e}). Examples: '0 6 * * *' — daily at 06:00 UTC, "
                "'0 */3 * * *' — every 3 hours, '30 9 * * 1-5' — weekdays at 09:30 UTC."
            ) from e
        return v

    @property
    def airtable_enabled(self) -> bool:
        """Airtable is used only when both key and base id are set."""
        return bool(self.airtable_api_key and self.airtable_base_id)

    @property
    def retry_policy(self) -> RetryPolicy:
        """The shared backoff+jitter policy (see src/resilience.py)."""
        return RetryPolicy(
            attempts=self.http_retry_attempts,
            initial_wait=self.http_retry_initial_wait,
            max_wait=self.http_retry_max_wait,
        )


@lru_cache
def get_settings() -> Settings:
    """Cached settings accessor (env is read once per process)."""
    return Settings()
