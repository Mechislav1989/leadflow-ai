"""Local JSONL CRM fallback for demo mode without Airtable keys (ADR-004)."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any
from uuid import uuid4

from src.contracts import OutreachDraft, VerifiedLead, utcnow
from src.crm.mapping import to_airtable_fields
from src.exceptions import CRMError
from src.logging_conf import get_logger

logger = get_logger(__name__)


class LocalFileCRM:
    """CRMClient implementation appending leads to a JSONL file.

    The record format mirrors the Airtable payload (same field mapping),
    so the two backends are interchangeable.
    """

    def __init__(self, path: str) -> None:
        self._path = Path(path)
        self._lock = asyncio.Lock()

    async def push(self, lead: VerifiedLead, draft: OutreachDraft | None = None) -> str:
        """Append one lead line; returns a synthetic record id."""
        domain = lead.company.candidate.domain
        record_id = f"local-{uuid4().hex[:12]}"
        entry: dict[str, Any] = {
            "record_id": record_id,
            "pushed_at": utcnow().isoformat(),
            "fields": to_airtable_fields(lead, draft),
        }
        try:
            async with self._lock:
                await asyncio.to_thread(self._append, entry)
        except OSError as e:
            raise CRMError(f"local CRM write failed for {domain}: {e}") from e
        logger.info("local_crm_pushed", extra={"domain": domain, "record_id": record_id})
        return record_id

    def _append(self, entry: dict[str, Any]) -> None:
        self._path.parent.mkdir(parents=True, exist_ok=True)
        with self._path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(entry, ensure_ascii=False) + "\n")
