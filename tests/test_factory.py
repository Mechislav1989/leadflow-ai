"""Factory tests: LLM provider selection for OpenRouter, retry wiring
for transient provider errors, JSON mode toggle (ADR-008)."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any, cast

import httpx2
import openai
import pytest
from src.config import Settings
from src.exceptions import ConfigError
from src.pipeline.factory import build_llm_completion, build_qualifier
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

    def test_openrouter_without_key_fails_fast(self) -> None:
        settings = Settings(_env_file=None, llm_provider="openrouter")
        with pytest.raises(ConfigError, match="OPENROUTER_API_KEY"):
            build_llm_completion(settings, _as_sdk_client(FakeLLMClient()))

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
