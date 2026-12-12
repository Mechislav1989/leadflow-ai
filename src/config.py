"""Application settings loaded from environment / .env (see docs/contracts.md §5)."""

from __future__ import annotations

from functools import lru_cache
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """All runtime knobs. Secrets must come from env / .env, never from code."""

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    # --- storage ---
    database_url: str = "sqlite+aiosqlite:///./data/leadflow.db"
    seeds_path: str = "data/seed_urls.txt"

    # --- discovery ---
    discovery_search: bool = True
    discovery_search_query: str = "shopify store Ukraine buy online"

    # --- qualification ---
    llm_provider: Literal["openai", "heuristic"] = "heuristic"
    openai_api_key: str = ""
    openai_base_url: str = "https://api.openai.com/v1"
    llm_model: str = "gpt-4o-mini"

    # --- CRM ---
    airtable_api_key: str = ""
    airtable_base_id: str = ""
    airtable_table: str = "Leads"
    local_crm_path: str = "data/leads.jsonl"

    # --- HTTP ---
    http_timeout_seconds: float = Field(default=15.0, gt=0)
    enrich_concurrency: int = Field(default=3, ge=1, le=10)
    enrich_max_bytes: int = Field(default=2_000_000, ge=1024)
    enrich_retry_attempts: int = Field(default=3, ge=1, le=5)

    # --- pipeline / scheduler ---
    pipeline_limit: int = Field(default=10, ge=1, le=100)
    pipeline_cron: str = "0 6 * * *"
    scheduler_enabled: bool = True

    # --- misc ---
    log_level: str = "INFO"

    @property
    def airtable_enabled(self) -> bool:
        """Airtable is used only when both key and base id are set."""
        return bool(self.airtable_api_key and self.airtable_base_id)


@lru_cache
def get_settings() -> Settings:
    """Cached settings accessor (env is read once per process)."""
    return Settings()
