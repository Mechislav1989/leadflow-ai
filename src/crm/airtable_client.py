"""Airtable CRM client (pyairtable) with retry on 429/5xx.

pyairtable's Table is synchronous, so calls run in a worker thread via
``asyncio.to_thread`` to avoid blocking the event loop.
"""

from __future__ import annotations

import asyncio
import re
from collections.abc import Iterable
from typing import Any, Protocol

from src.contracts import OutreachDraft, VerifiedLead
from src.crm.mapping import to_airtable_fields
from src.exceptions import CRMError
from src.logging_conf import get_logger
from src.resilience import RetryPolicy, call_with_retry

logger = get_logger(__name__)

_SELECT_OPTION_ERROR = "INVALID_MULTIPLE_CHOICE_OPTIONS"
#: Matches the rejected option inside the Airtable error message, e.g.
#: 'Insufficient permissions to create new select option ""woocommerce""'
#: (the quotes come doubled through the pyairtable repr chain).
_SELECT_OPTION_RE = re.compile(r'select option\s*"+([^"]+?)"+')


class AirtableTableLike(Protocol):
    """Structural type for pyairtable.Table (and test fakes).

    ``fields`` and return values are typed ``Any`` because
    pyairtable's own signature is a narrower typed union that cannot
    satisfy a structural protocol parameter.
    """

    def create(self, fields: Any) -> Any: ...

    def all(self, **options: Any) -> Any: ...

    def batch_delete(self, record_ids: Iterable[Any]) -> Any: ...


def _is_transient(exc: BaseException) -> bool:
    """Retry on HTTP 429 and 5xx (pyairtable raises requests.HTTPError)."""
    response = getattr(exc, "response", None)
    status = getattr(response, "status_code", None)
    return status is not None and (status == 429 or status >= 500)


def _select_option_hint(exc: BaseException) -> str:
    """Actionable hint for Airtable 422 select-option failures ('' otherwise).

    Example: the Platform field is a single select and does not have
    the option "woocommerce". Data-scoped tokens cannot create select
    options, so the error message tells the user to add the option in
    the Airtable UI (or convert the field to plain text).
    """
    response = getattr(exc, "response", None)
    if getattr(response, "status_code", None) != 422:
        return ""
    body = str(getattr(response, "text", "") or "")
    if _SELECT_OPTION_ERROR not in body:
        return ""
    match = _SELECT_OPTION_RE.search(body)
    option = match.group(1) if match is not None else "this value"
    return (
        f"Airtable select field rejected the value {option!r}: add that option "
        "to the field in the Airtable UI (or convert the field to plain "
        "text) — an API token cannot create select options"
    )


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
            hint = _select_option_hint(e)
            message = f"Airtable push failed for {domain}: {e}"
            if hint:
                message = f"{message} — {hint}"
            raise CRMError(message) from e
        record_id = str(record["id"])
        logger.info("airtable_pushed", extra={"domain": domain, "record_id": record_id})
        return record_id

    async def delete_all(self) -> int:
        """Delete every record in the table.

        Used by ``python -m src reset-demo --crm`` so a camera run
        starts from an empty CRM instead of piling up duplicates.
        Returns the number of deleted records.
        """
        try:
            deleted: int = await call_with_retry(
                lambda: asyncio.to_thread(self._delete_all_sync),
                policy=self._retry_policy,
                retry_on=_is_transient,
                label="airtable:delete_all",
            )
        except Exception as e:
            raise CRMError(f"Airtable delete-all failed: {e}") from e
        logger.info("airtable_delete_all", extra={"deleted": deleted})
        return deleted

    def _delete_all_sync(self) -> int:
        """Fetch all record ids, then delete them in batches (pyairtable)."""
        record_ids = [str(record["id"]) for record in self._table.all()]
        if record_ids:
            self._table.batch_delete(record_ids)
        return len(record_ids)
