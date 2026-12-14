"""Airtable CRM client (pyairtable) with retry on 429/5xx.

pyairtable's Table is synchronous, so calls run in a worker thread via
``asyncio.to_thread`` to avoid blocking the event loop.
"""

from __future__ import annotations

import asyncio
from typing import Any, Protocol

from src.contracts import OutreachDraft, VerifiedLead
from src.crm.mapping import to_airtable_fields
from src.exceptions import CRMError
from src.logging_conf import get_logger
from src.resilience import RetryPolicy, call_with_retry

logger = get_logger(__name__)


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

    def __init__(self, table: AirtableTableLike, retry_policy: RetryPolicy | None = None) -> None:
        self._table = table
        self._retry_policy = retry_policy if retry_policy is not None else RetryPolicy()

    async def push(self, lead: VerifiedLead, draft: OutreachDraft | None = None) -> str:
        """Create an Airtable record; retries transient errors, raises CRMError."""
        domain = lead.company.candidate.domain
        fields = to_airtable_fields(lead, draft)
        try:
            record: Any = await call_with_retry(
                lambda: asyncio.to_thread(self._table.create, fields),
                policy=self._retry_policy,
                retry_on=_is_transient,
                label=f"airtable:{domain}",
            )
        except Exception as e:
            raise CRMError(f"Airtable push failed for {domain}: {e}") from e
        record_id = str(record["id"])
        logger.info("airtable_pushed", extra={"domain": domain, "record_id": record_id})
        return record_id
