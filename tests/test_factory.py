"""Factory tests: LLM provider selection for OpenRouter, graceful
fallbacks without keys, retry wiring for transient provider errors,
JSON mode toggle, search backend selection (ADR-004, ADR-008)."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import httpx
import httpx2
import openai
import pytest
from src.config import Settings
from src.discovery.search import DuckDuckGoSearch
from src.discovery.serper import SerperSearch
from src.pipeline.factory import build_llm_completion, build_qualifier, build_search
from src.qualification.fallback import FallbackQualifier
from src.resilience import RetryPolicy


class FakeLLMClient:
    """Minimal stand-in for openai.AsyncOpenAI (records create() kwargs)."""

    def __init__(self, content: str = '{"score": 80}') -> None:
        self.content = content
        self.requests: list[dict[str, Any]] = []
        self.errors: list[Exception] = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    async def _create(self, **kwargs: Any) -> Any:
        self.requests.append(kwargs)
        if self.errors:
            raise self.errors.pop(0)
        message = SimpleNamespace(content=self.content)
        return SimpleNamespace(choices=[SimpleNamespace(message=message)])


def _as_sdk_client(fake: FakeLLMClient) -> openai.AsyncOpenAI:
    """Cast point: the fake mirrors the SDK surface the factory calls."""
    return cast(openai.AsyncOpenAI, fake)


def _rate_limit_error() -> openai.RateLimitError:
    response = httpx2.Response(429, request=httpx2.Request("GET", "https://openrouter.ai/api/v1"))
    return openai.RateLimitError("rate limited", response=response, body=None)


def _settings(**kwargs: Any) -> Settings:
    return Settings(
        _env_file=None,
        llm_provider="openrouter",
        openrouter_api_key="test-key",
        http_retry_attempts=3,
        http_retry_initial_wait=0.0,
        http_retry_max_wait=0.0,
        **kwargs,
    )


class TestBuildLLMCompletion:
    async def test_heuristic_mode_returns_none(self) -> None:
        settings = Settings(_env_file=None)  # default provider: heuristic
        assert build_llm_completion(settings, _as_sdk_client(FakeLLMClient())) is None

    async def test_openrouter_without_key_falls_back_to_heuristic(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        """Missing key degrades loudly, it does not crash the run (ADR-004)."""
        settings = Settings(_env_file=None, llm_provider="openrouter")
        with caplog.at_level("WARNING", logger="src.pipeline.factory"):
            completion = build_llm_completion(settings, _as_sdk_client(FakeLLMClient()))
        assert completion is None
        assert any("llm_fallback_to_heuristic" in r.message for r in caplog.records)
        # the run stays alive: the heuristic qualifier is selected
        _qualifier, name = build_qualifier(settings, None)
        assert name == "heuristic"

    async def test_completion_returns_content(self) -> None:
        client = FakeLLMClient(content='{"score": 80}')
        completion = build_llm_completion(_settings(), _as_sdk_client(client))
        assert completion is not None
        assert await completion("prompt") == '{"score": 80}'

    async def test_request_uses_openrouter_model_and_json_mode(self) -> None:
        client = FakeLLMClient()
        completion = build_llm_completion(_settings(), _as_sdk_client(client))
        assert completion is not None
        await completion("prompt")
        request = client.requests[0]
        assert request["model"] == "openai/gpt-4o-mini"
        assert request["response_format"] == {"type": "json_object"}
        assert request["temperature"] == 0.0

    async def test_json_mode_can_be_disabled(self) -> None:
        settings = _settings(llm_json_mode=False)
        client = FakeLLMClient()
        completion = build_llm_completion(settings, _as_sdk_client(client))
        assert completion is not None
        await completion("prompt")
        # `omit` means the field is not sent in the HTTP request
        assert client.requests[0]["response_format"] is openai.omit

    async def test_transient_provider_error_is_retried(self) -> None:
        client = FakeLLMClient()
        client.errors = [_rate_limit_error()]
        completion = build_llm_completion(_settings(), _as_sdk_client(client))
        assert completion is not None
        result = await completion("prompt")
        assert result == '{"score": 80}'
        assert len(client.requests) == 2  # one retry after the 429

    async def test_non_transient_provider_error_fails_fast(self) -> None:
        client = FakeLLMClient()
        response = httpx2.Response(
            400, request=httpx2.Request("GET", "https://openrouter.ai/api/v1")
        )
        client.errors = [openai.BadRequestError("bad request", response=response, body=None)]
        completion = build_llm_completion(_settings(), _as_sdk_client(client))
        assert completion is not None
        with pytest.raises(openai.BadRequestError):
            await completion("prompt")
        assert len(client.requests) == 1

    async def test_empty_completion_content_raises(self) -> None:
        client = FakeLLMClient(content="   ")
        completion = build_llm_completion(_settings(), _as_sdk_client(client))
        assert completion is not None
        with pytest.raises(ValueError, match="empty completion content"):
            await completion("prompt")


class TestBuildQualifier:
    def test_heuristic_provider_selected_by_default(self) -> None:
        _, name = build_qualifier(Settings(_env_file=None), None)
        assert name == "heuristic"

    def test_openrouter_provider_name_includes_model(self) -> None:
        client = FakeLLMClient()
        completion = build_llm_completion(_settings(), _as_sdk_client(client))
        assert completion is not None
        _, name = build_qualifier(_settings(), completion)
        assert name == "openrouter:openai/gpt-4o-mini"

    def test_llm_mode_wraps_llm_with_heuristic_fallback(self) -> None:
        """A dead provider must cost accuracy, not the lead: the LLM
        qualifier is decorated with the deterministic heuristic."""
        client = FakeLLMClient()
        completion = build_llm_completion(_settings(), _as_sdk_client(client))
        assert completion is not None
        qualifier, _ = build_qualifier(_settings(), completion)
        assert isinstance(qualifier, FallbackQualifier)


class TestSettingsRetryPolicy:
    def test_settings_map_to_retry_policy(self) -> None:
        settings = Settings(
            _env_file=None,
            http_retry_attempts=4,
            http_retry_initial_wait=0.5,
            http_retry_max_wait=8.0,
        )
        policy = settings.retry_policy
        assert policy == RetryPolicy(attempts=4, initial_wait=0.5, max_wait=8.0)

    def test_openrouter_defaults(self) -> None:
        settings = Settings(_env_file=None)
        assert settings.openrouter_base_url == "https://openrouter.ai/api/v1"
        assert settings.llm_model == "openai/gpt-4o-mini"
        assert settings.llm_json_mode is True


class TestBuildSearch:
    def test_disabled_search_returns_none(self) -> None:
        settings = Settings(_env_file=None, discovery_search=False)
        assert build_search(settings, cast(httpx.AsyncClient, object())) is None

    def test_duckduckgo_is_the_default_backend(self) -> None:
        settings = Settings(_env_file=None)
        search = build_search(settings, cast(httpx.AsyncClient, object()))
        assert isinstance(search, DuckDuckGoSearch)

    def test_serper_selected_with_key(self) -> None:
        settings = Settings(
            _env_file=None, discovery_search_provider="serper", serper_api_key="serper-key"
        )
        search = build_search(settings, cast(httpx.AsyncClient, object()))
        assert isinstance(search, SerperSearch)

    def test_serper_without_key_falls_back_to_duckduckgo(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        settings = Settings(_env_file=None, discovery_search_provider="serper", serper_api_key="")
        with caplog.at_level("WARNING", logger="src.pipeline.factory"):
            search = build_search(settings, cast(httpx.AsyncClient, object()))
        assert isinstance(search, DuckDuckGoSearch)
        assert any("search_fallback_to_duckduckgo" in r.message for r in caplog.records)

    def test_serper_key_without_provider_switch_is_ignored_loudly(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        """A key without DISCOVERY_SEARCH_PROVIDER=serper is a silent no-op
        otherwise — the most confusing trap while debugging an empty
        discovery, so it must warn naming the variable to set."""
        settings = Settings(_env_file=None, serper_api_key="some-key")
        with caplog.at_level("WARNING", logger="src.pipeline.factory"):
            search = build_search(settings, cast(httpx.AsyncClient, object()))
        assert isinstance(search, DuckDuckGoSearch)
        assert any("serper_key_ignored" in r.message for r in caplog.records)

    def test_duckduckgo_default_logs_no_warnings(self, caplog: pytest.LogCaptureFixture) -> None:
        """A clean default configuration must not produce log noise."""
        settings = Settings(_env_file=None)
        with caplog.at_level("WARNING", logger="src.pipeline.factory"):
            search = build_search(settings, cast(httpx.AsyncClient, object()))
        assert isinstance(search, DuckDuckGoSearch)
        assert not caplog.records


class TestBuildOrchestratorArtifacts:
    async def test_reporter_and_notifier_wired_from_settings(self, tmp_path: Path) -> None:
        """JsonFileReporter is always wired; SlackNotifier only with a
        webhook URL (ADR-010)."""
        from sqlalchemy.ext.asyncio import (
            async_sessionmaker,
            create_async_engine,
        )
        from src.pipeline.factory import build_orchestrator
        from src.storage.models import Base

        engine = create_async_engine("sqlite+aiosqlite:///:memory:")
        async with engine.begin() as conn:
            await conn.run_sync(Base.metadata.create_all)
        factory = async_sessionmaker(engine, expire_on_commit=False)
        try:
            async with httpx.AsyncClient() as client:
                settings = _settings(
                    reports_dir=str(tmp_path / "reports"),
                    slack_webhook_url="https://hooks.slack.com/services/T/B/x",
                )
                orchestrator = build_orchestrator(
                    settings, client, factory, _as_sdk_client(FakeLLMClient())
                )
                # White-box: verify the wiring done by the factory.
                assert orchestrator._reporter is not None
                assert orchestrator._notifier is not None

                bare = build_orchestrator(
                    _settings(), client, factory, _as_sdk_client(FakeLLMClient())
                )
                assert bare._reporter is not None  # report file always
                assert bare._notifier is None  # no webhook -> no notifier
        finally:
            await engine.dispose()
