from __future__ import annotations

from typing import TYPE_CHECKING, Protocol

import httpx

from src.logging_conf import get_logger
from src.pipeline.report import format_run_summary

if TYPE_CHECKING:
    from src.pipeline.orchestrator import RunResult

logger = get_logger(__name__)


class RunNotifier(Protocol):
    """Publishes a run summary to an external channel."""

    async def notify(self, result: RunResult) -> None: ...


class SlackNotifier:
    """Posts the run summary to a Slack Incoming Webhook.

    Incoming Webhooks need no authentication besides the URL itself and
    accept ``{"text": ...}``. One attempt, short timeout: notifications
    are not worth a retry budget (ADR-008 covers money-bearing calls).
    """

    def __init__(self, http_client: httpx.AsyncClient, webhook_url: str) -> None:
        self._client = http_client
        self._url = webhook_url

    async def notify(self, result: RunResult) -> None:
        """Send the summary; any failure is logged, never raised."""
        try:
            response = await self._client.post(
                self._url,
                json={"text": format_run_summary(result)},
                timeout=10.0,
            )
            response.raise_for_status()
        except Exception as e:
            logger.warning(
                "slack_notify_failed",
                extra={"run_id": result.run_id, "err": str(e)[:200]},
            )
            return
        logger.info("slack_notified", extra={"run_id": result.run_id})


__all__ = ["RunNotifier", "SlackNotifier"]
