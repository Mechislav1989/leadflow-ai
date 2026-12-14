from __future__ import annotations

import asyncio
import random
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from functools import partial

import httpx
import openai
from tenacity import (
    AsyncRetrying,
    RetryCallState,
    retry_if_exception,
    stop_after_attempt,
)
from tenacity.wait import wait_base

from src.logging_conf import get_logger

logger = get_logger(__name__)

#: Async sleep callable; injectable so tests can observe retry delays.
Sleep = Callable[[float], Awaitable[None]]


async def _default_sleep(seconds: float) -> None:
    """Sleep between retries (equivalent to tenacity's nap.sleep)."""
    await asyncio.sleep(seconds)


def is_transient_http_error(exc: BaseException) -> bool:
    """True for timeouts, transport errors, HTTP 429 and 5xx responses.

    Covers raw httpx exceptions plus the openai SDK error hierarchy —
    OpenRouter failures surface through the same SDK because its API
    is OpenAI-compatible (ADR-008).
    """
    if isinstance(exc, (httpx.TimeoutException, httpx.TransportError)):
        return True
    if isinstance(exc, httpx.HTTPStatusError):
        status = exc.response.status_code
        return status == 429 or status >= 500
    if isinstance(exc, openai.APIStatusError):
        status = exc.status_code
        return status == 429 or status >= 500
    # APITimeoutError is a subclass of APIConnectionError
    return isinstance(exc, openai.APIConnectionError)


@dataclass(frozen=True)
class RetryPolicy:
    """Backoff parameters shared by all network clients.

    ``attempts`` is the total number of calls (1 = no retries).
    The n-th failed attempt waits ``uniform(0, min(max_wait,
    initial_wait * 2**(n-1)))`` seconds.
    """

    attempts: int = 3
    initial_wait: float = 1.0
    max_wait: float = 10.0

    def __post_init__(self) -> None:
        if self.attempts < 1:
            raise ValueError("attempts must be >= 1")
        if self.initial_wait < 0 or self.max_wait < 0:
            raise ValueError("waits must be >= 0")
        if self.initial_wait > self.max_wait:
            raise ValueError("initial_wait must be <= max_wait")

    def wait_seconds(self, failed_attempt: int) -> float:
        """Full-jitter delay for the n-th failed attempt (1-based)."""
        cap = min(self.max_wait, self.initial_wait * (2 ** (failed_attempt - 1)))
        return random.uniform(0, cap)


class _PolicyWait(wait_base):
    """tenacity adapter: delegates the wait to a RetryPolicy."""

    def __init__(self, policy: RetryPolicy) -> None:
        self.policy = policy

    def __call__(self, retry_state: RetryCallState) -> float:
        return self.policy.wait_seconds(retry_state.attempt_number)


def _log_retry(retry_state: RetryCallState, *, label: str = "") -> None:
    """Warn about a failed attempt and the delay scheduled for the next."""
    outcome = retry_state.outcome
    err_name = type(outcome.exception()).__name__ if outcome is not None else ""
    next_action = retry_state.next_action
    delay = next_action.sleep if next_action is not None else 0.0
    logger.warning(
        "retry_scheduled",
        extra={
            "label": label,
            "attempt": retry_state.attempt_number,
            "delay_s": round(delay if delay is not None else 0.0, 2),
            "err": err_name,
        },
    )


async def call_with_retry[T](
    operation: Callable[[], Awaitable[T]],
    *,
    policy: RetryPolicy,
    retry_on: Callable[[BaseException], bool] = is_transient_http_error,
    label: str = "",
    sleep: Sleep | None = None,
) -> T:
    """Run an async operation with exponential backoff + full jitter.

    Retries only exceptions accepted by ``retry_on``; after the last
    attempt the final error is re-raised unchanged. ``sleep`` is
    injectable for tests (defaults to tenacity's asyncio sleep).
    """
    retrying = AsyncRetrying(
        stop=stop_after_attempt(policy.attempts),
        wait=_PolicyWait(policy),
        retry=retry_if_exception(retry_on),
        reraise=True,
        before_sleep=partial(_log_retry, label=label),
        sleep=sleep if sleep is not None else _default_sleep,
    )
    async for attempt in retrying:
        with attempt:
            return await operation()
    raise AssertionError("unreachable: AsyncRetrying always returns or raises")
