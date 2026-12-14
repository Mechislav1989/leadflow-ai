"""Resilience tests: transient-error detection, backoff + full jitter,
attempt accounting (ADR-008)."""

from __future__ import annotations

import httpx
import httpx2
import openai
import pytest
from src.resilience import (
    RetryPolicy,
    call_with_retry,
    is_transient_http_error,
)


def _response(status: int) -> httpx.Response:
    """A real httpx.Response for httpx.HTTPStatusError."""
    request = httpx.Request("GET", "https://api.example.com/")
    return httpx.Response(status, request=request)


def _openai_response(status: int) -> httpx2.Response:
    """openai 3.x exceptions expect its vendored httpx2 response type."""
    request = httpx2.Request("GET", "https://api.example.com/")
    return httpx2.Response(status, request=request)


def _status_error(status: int) -> httpx.HTTPStatusError:
    """Build a real httpx.HTTPStatusError for the given status code."""
    response = _response(status)
    return httpx.HTTPStatusError("err", request=response.request, response=response)


class TestIsTransientHttpError:
    def test_timeout_is_transient(self) -> None:
        assert is_transient_http_error(httpx.ConnectTimeout("t")) is True

    def test_transport_error_is_transient(self) -> None:
        assert is_transient_http_error(httpx.ConnectError("refused")) is True

    @pytest.mark.parametrize("status", [429, 500, 502, 503, 504])
    def test_throttle_and_server_errors_are_transient(self, status: int) -> None:
        assert is_transient_http_error(_status_error(status)) is True

    @pytest.mark.parametrize("status", [400, 401, 403, 404, 422])
    def test_client_errors_are_not_transient(self, status: int) -> None:
        assert is_transient_http_error(_status_error(status)) is False

    def test_openai_rate_limit_is_transient(self) -> None:
        exc = openai.RateLimitError("rate limited", response=_openai_response(429), body=None)
        assert is_transient_http_error(exc) is True

    def test_openai_connection_error_is_transient(self) -> None:
        request = httpx2.Request("GET", "https://api.example.com/")
        assert is_transient_http_error(openai.APIConnectionError(request=request)) is True

    def test_openai_bad_request_is_not_transient(self) -> None:
        exc = openai.BadRequestError("bad", response=_openai_response(400), body=None)
        assert is_transient_http_error(exc) is False

    def test_value_error_is_not_transient(self) -> None:
        assert is_transient_http_error(ValueError("nope")) is False


class TestRetryPolicy:
    def test_rejects_zero_attempts(self) -> None:
        with pytest.raises(ValueError, match="attempts"):
            RetryPolicy(attempts=0)

    def test_rejects_initial_wait_above_max(self) -> None:
        with pytest.raises(ValueError, match="max_wait"):
            RetryPolicy(initial_wait=20.0, max_wait=10.0)

    def test_first_retry_capped_at_double_initial_wait(self) -> None:
        policy = RetryPolicy(attempts=3, initial_wait=1.0, max_wait=10.0)
        for _ in range(100):
            assert 0.0 <= policy.wait_seconds(1) <= 2.0

    def test_wait_never_exceeds_max(self) -> None:
        policy = RetryPolicy(attempts=3, initial_wait=4.0, max_wait=10.0)
        for attempt in range(1, 10):
            for _ in range(100):
                assert 0.0 <= policy.wait_seconds(attempt) <= 10.0

    def test_jitter_is_random(self) -> None:
        # two identical attempts must be able to produce different waits
        policy = RetryPolicy(attempts=5, initial_wait=1.0, max_wait=10.0)
        waits = {round(policy.wait_seconds(4), 6) for _ in range(50)}
        assert len(waits) > 1


class TestCallWithRetry:
    async def test_returns_without_retry_on_success(self) -> None:
        calls = []

        async def op() -> str:
            calls.append(1)
            return "ok"

        result = await call_with_retry(op, policy=RetryPolicy(attempts=3))
        assert result == "ok"
        assert len(calls) == 1

    async def test_retries_transient_error_then_succeeds(self) -> None:
        calls = []

        async def op() -> str:
            calls.append(1)
            if len(calls) < 3:
                raise _status_error(503)
            return "ok"

        result = await call_with_retry(op, policy=RetryPolicy(attempts=3))
        assert result == "ok"
        assert len(calls) == 3

    async def test_reraises_last_error_after_attempts_exhausted(self) -> None:
        calls = []

        async def op() -> str:
            calls.append(1)
            raise _status_error(500)

        with pytest.raises(httpx.HTTPStatusError):
            await call_with_retry(op, policy=RetryPolicy(attempts=3))
        assert len(calls) == 3

    async def test_non_transient_error_fails_fast(self) -> None:
        calls = []

        async def op() -> str:
            calls.append(1)
            raise _status_error(403)

        with pytest.raises(httpx.HTTPStatusError):
            await call_with_retry(op, policy=RetryPolicy(attempts=3))
        assert len(calls) == 1

    async def test_waits_respect_jitter_bounds_between_attempts(self) -> None:
        """The sleep injected between attempts stays within policy bounds."""
        delays: list[float] = []

        async def sleep(delay: float) -> None:
            delays.append(delay)

        calls = []

        async def op() -> str:
            calls.append(1)
            if len(calls) < 3:
                raise _status_error(429)
            return "ok"

        policy = RetryPolicy(attempts=3, initial_wait=0.5, max_wait=1.0)
        result = await call_with_retry(op, policy=policy, sleep=sleep)

        assert result == "ok"
        assert len(delays) == 2
        # attempt n waits uniform(0, min(max, initial * 2**(n-1)))
        assert 0.0 <= delays[0] <= 0.5
        assert 0.0 <= delays[1] <= 1.0

    async def test_zero_wait_policy_sleeps_nothing(self) -> None:
        delays: list[float] = []

        async def sleep(delay: float) -> None:
            delays.append(delay)

        async def op() -> str:
            raise _status_error(500)

        with pytest.raises(httpx.HTTPStatusError):
            await call_with_retry(
                op, policy=RetryPolicy(attempts=3, initial_wait=0.0, max_wait=0.0), sleep=sleep
            )
        assert delays == [0.0, 0.0]

    async def test_single_attempt_never_retries(self) -> None:
        calls = []

        async def op() -> str:
            calls.append(1)
            raise _status_error(500)

        with pytest.raises(httpx.HTTPStatusError):
            await call_with_retry(op, policy=RetryPolicy(attempts=1))
        assert len(calls) == 1
