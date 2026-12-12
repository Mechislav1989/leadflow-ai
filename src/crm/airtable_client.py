"""Airtable CRM client (pyairtable) with retry on 429/5xx.

pyairtable's Table is synchronous, so calls run in a worker thread via
``asyncio.to_thread`` to avoid blocking the event loop.
"""

from __future__ import annotations

import asyncio
from typing import Any, Protocol

from tenacity import (
    AsyncRetrying,
    retry_if_exception,
    stop_after_attempt,
    wait_fixed,
)

from src.contracts import VerifiedLead
from src.crm.mapping import to_airtable_fields
from src.exceptions import CRMError
from src.logging_conf import get_logger

logger = get_logger(__name__)

_MAX_ATTEMPTS = 3


class AirtableTableLike(Protocol):
    """Structural type for pyairtable.Table (and test fakes).

    ``fields`` and the return value are typed ``Any`` because
    pyairtable's own signature is a narrower typed union that cannot
    satisfy a structural protocol parameter (see ADR-002 notes).
    """

    def create(self, fields: Any) -> Any: ...


def _is_transient(exc: BaseException) -> bool:
    """Retry on HTTP 429 and 5xx (pyairtable raises requests.HTTPError)."""
    response = getattr(exc, "response", None)
    status = getattr(response, "status_code", None)
    return status is not None and (status == 429 or status >= 500)


class AirtableCRMClient:
    """CRMClient implementation writing to an Airtable table."""

    def __init__(self, table: AirtableTableLike, retry_wait_seconds: float = 1.0) -> None:
        self._table = table
        self._retry_wait_seconds = retry_wait_seconds

    async def push(self, lead: VerifiedLead) -> str:
        """Create an Airtable record; retries transient errors, raises CRMError."""
        domain = lead.company.candidate.domain
        fields = to_airtable_fields(lead)
        record: Any = None
        try:
            async for attempt in AsyncRetrying(
                stop=stop_after_attempt(_MAX_ATTEMPTS),
                wait=wait_fixed(self._retry_wait_seconds),
                retry=retry_if_exception(_is_transient),
                reraise=True,
            ):
                with attempt:
                    record = await asyncio.to_thread(self._table.create, fields)
        except Exception as e:
            raise CRMError(f"Airtable push failed for {domain}: {e}") from e
        assert record is not None  # AsyncRetrying returns or raises
        record_id = str(record["id"])
        logger.info("airtable_pushed", extra={"domain": domain, "record_id": record_id})
        return record_id
