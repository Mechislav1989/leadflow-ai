"""Application settings loaded from environment / .env"""

from __future__ import annotations

import json
from functools import lru_cache
from typing import Annotated, Literal

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict

from src.resilience import RetryPolicy

# Default search queries covering the ICP (small e-commerce, UA/PL).
# Kept in code so a fresh clone finds leads with zero manual input;
# override with DISCOVERY_SEARCH_QUERIES (JSON list or 'q1|q2' string).
DEFAULT_SEARCH_QUERIES: list[str] = [
    "shopify store Україна купити",
    "інтернет магазин Shopify Україна",
    "sklep internetowy WooCommerce Polska",
    "woocommerce store Poland online",
    "shopify store Poland buy online",
]


class Settings(BaseSettings):
    """All runtime knobs. Secrets must come from env / .env, never from code."""

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    # --- storage ---
    database_url: str = "sqlite+aiosqlite:///./data/leadflow.db"
    seeds_path: str = "data/seed_urls.txt"

    # --- discovery ---
    discovery_search: bool = True
    # NoDecode: the env source must NOT json-decode this field — the
    # validator below accepts both a JSON array and a 'q1|q2' string.
    discovery_search_queries: Annotated[list[str], NoDecode] = Field(
        default_factory=lambda: list(DEFAULT_SEARCH_QUERIES)
    )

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

    # --- LLM (OpenRouter; ADR-002, ADR-008) ---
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
    # Shared retry policy: exponential backoff + full jitter (ADR-008).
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

    @property
    def airtable_enabled(self) -> bool:
        """Airtable is used only when both key and base id are set."""
        return bool(self.airtable_api_key and self.airtable_base_id)

    @property
    def retry_policy(self) -> RetryPolicy:
        """The shared backoff+jitter policy (see src/resilience.py, ADR-008)."""
        return RetryPolicy(
            attempts=self.http_retry_attempts,
            initial_wait=self.http_retry_initial_wait,
            max_wait=self.http_retry_max_wait,
        )


@lru_cache
def get_settings() -> Settings:
    """Cached settings accessor (env is read once per process)."""
    return Settings()
