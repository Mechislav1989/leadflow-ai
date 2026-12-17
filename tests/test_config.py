"""Config tests: defaults, query list parsing (JSON / pipe / empty)."""

from __future__ import annotations

import pytest
from pydantic import ValidationError
from src.config import DEFAULT_SEARCH_QUERIES, Settings


class TestDefaults:
    def test_search_enabled_by_default(self) -> None:
        settings = Settings(_env_file=None)
        assert settings.discovery_search is True

    def test_default_queries_cover_the_icp(self) -> None:
        settings = Settings(_env_file=None)
        assert settings.discovery_search_queries == DEFAULT_SEARCH_QUERIES
        assert len(settings.discovery_search_queries) >= 3


class TestQueryParsing:
    def test_pipe_separated_string(self) -> None:
        settings = Settings(_env_file=None, discovery_search_queries="q1 | q2|q3")
        assert settings.discovery_search_queries == ["q1", "q2", "q3"]

    def test_json_array(self) -> None:
        settings = Settings(_env_file=None, discovery_search_queries='["a","b"]')
        assert settings.discovery_search_queries == ["a", "b"]

    def test_empty_string_falls_back_to_defaults(self) -> None:
        # docker-compose passes an empty value when nothing is configured
        settings = Settings(_env_file=None, discovery_search_queries="")
        assert settings.discovery_search_queries == DEFAULT_SEARCH_QUERIES

    def test_pipe_string_from_real_env_var(self, monkeypatch: object) -> None:

        mp: pytest.MonkeyPatch = monkeypatch  # type: ignore[assignment]
        mp.setenv("DISCOVERY_SEARCH_QUERIES", "from env one|from env two")
        settings = Settings(_env_file=None)
        assert settings.discovery_search_queries == ["from env one", "from env two"]

    def test_empty_value_from_real_env_var(self, monkeypatch: object) -> None:

        mp: pytest.MonkeyPatch = monkeypatch  # type: ignore[assignment]
        mp.setenv("DISCOVERY_SEARCH_QUERIES", "")
        settings = Settings(_env_file=None)
        assert settings.discovery_search_queries == DEFAULT_SEARCH_QUERIES


class TestAirtableFlag:
    def test_airtable_requires_both_key_and_base(self) -> None:
        settings = Settings(_env_file=None, airtable_api_key="key", airtable_base_id="")
        assert settings.airtable_enabled is False
        settings = Settings(_env_file=None, airtable_api_key="key", airtable_base_id="base")
        assert settings.airtable_enabled is True


class TestLLMSettings:
    def test_provider_accepts_openrouter_and_heuristic_only(self) -> None:
        assert Settings(_env_file=None).llm_provider == "heuristic"
        assert Settings(_env_file=None, llm_provider="openrouter").llm_provider == "openrouter"
        with pytest.raises(ValidationError):
            Settings(_env_file=None, llm_provider="openai")  # pydantic rejects at runtime

    def test_retry_defaults(self) -> None:
        settings = Settings(_env_file=None)
        assert settings.http_retry_attempts == 3
        assert settings.http_retry_initial_wait == 1.0
        assert settings.http_retry_max_wait == 10.0


class TestSearchSettings:
    def test_duckduckgo_is_the_default_backend(self) -> None:
        """A fresh clone works with zero keys; DDG needs none (ADR-004)."""
        settings = Settings(_env_file=None)
        assert settings.discovery_search_provider == "duckduckgo"
        assert settings.serper_api_key == ""
        assert settings.serper_base_url == "https://google.serper.dev"

    def test_provider_accepts_only_known_backends(self) -> None:
        with pytest.raises(ValidationError):
            Settings(_env_file=None, discovery_search_provider="bing")


class TestCronValidation:
    def test_valid_crontabs_pass(self) -> None:
        for cron in ("0 6 * * *", "0 */3 * * *", "30 9 * * 1-5"):
            assert Settings(_env_file=None, pipeline_cron=cron).pipeline_cron == cron

    def test_short_cron_is_rejected_with_actionable_message(self) -> None:
        # '0 */3' (2 fields) once crashed the app deep in the FastAPI
        # lifespan with APScheduler's cryptic 'Wrong number of fields'.
        with pytest.raises(ValidationError, match="PIPELINE_CRON"):
            Settings(_env_file=None, pipeline_cron="0 */3")

    def test_garbage_cron_is_rejected(self) -> None:
        with pytest.raises(ValidationError, match="PIPELINE_CRON"):
            Settings(_env_file=None, pipeline_cron="banana")

    def test_error_message_names_the_expected_format(self) -> None:
        with pytest.raises(ValidationError) as exc_info:
            Settings(_env_file=None, pipeline_cron="0 6")
        assert "5-field crontab" in str(exc_info.value)
        assert "minute hour day-of-month month day-of-week" in str(exc_info.value)
