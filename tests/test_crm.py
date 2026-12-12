"""CRM tests: field mapping, Airtable retry, local JSONL fallback."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from src.crm.airtable_client import AirtableCRMClient
from src.crm.local_client import LocalFileCRM
from src.crm.mapping import to_airtable_fields
from src.exceptions import CRMError

from tests.conftest import FakeHTTPError, make_verified_lead


class FakeAirtableTable:
    """Airtable table stub with scripted responses / failures."""

    def __init__(
        self,
        results: list[object] | None = None,
    ) -> None:
        self._results = list(results or [{"id": "rec-ok"}])
        self.calls = 0

    def create(self, fields: dict[str, object]) -> dict[str, object]:
        """Pop the next scripted result (a dict record or an exception)."""
        self.calls += 1
        result = self._results.pop(0)
        if isinstance(result, Exception):
            raise result
        return result  # type: ignore[return-value]


class TestMapping:
    def test_all_fields_present(self) -> None:
        lead = make_verified_lead()
        fields = to_airtable_fields(lead)
        assert set(fields) == {
            "Company",
            "Domain",
            "Website",
            "Platform",
            "Score",
            "Reason",
            "Status",
            "Evidence",
            "Missing Info",
        }
        assert fields["Domain"] == "example.com"
        assert fields["Platform"] == "shopify"
        assert fields["Score"] == 80

    def test_company_falls_back_to_domain(self) -> None:
        lead = make_verified_lead()
        lead = lead.model_copy(update={"company": lead.company.model_copy(update={"name": None})})
        assert to_airtable_fields(lead)["Company"] == "example.com"


class TestAirtableClient:
    async def test_push_success(self) -> None:
        table = FakeAirtableTable([{"id": "rec-123", "fields": {}}])
        client = AirtableCRMClient(table, retry_wait_seconds=0)
        record_id = await client.push(make_verified_lead())
        assert record_id == "rec-123"
        assert table.calls == 1

    async def test_retry_on_429_then_success(self) -> None:
        table = FakeAirtableTable(
            [FakeHTTPError(429), FakeHTTPError(429), {"id": "rec-after-retry"}]
        )
        client = AirtableCRMClient(table, retry_wait_seconds=0)
        record_id = await client.push(make_verified_lead())
        assert record_id == "rec-after-retry"
        assert table.calls == 3

    async def test_gives_up_after_three_attempts(self) -> None:
        table = FakeAirtableTable([FakeHTTPError(429)] * 3)
        client = AirtableCRMClient(table, retry_wait_seconds=0)
        with pytest.raises(CRMError):
            await client.push(make_verified_lead())
        assert table.calls == 3

    async def test_no_retry_on_400(self) -> None:
        table = FakeAirtableTable([FakeHTTPError(400)])
        client = AirtableCRMClient(table, retry_wait_seconds=0)
        with pytest.raises(CRMError):
            await client.push(make_verified_lead())
        assert table.calls == 1  # client errors are not transient


class TestLocalFileCRM:
    async def test_writes_jsonl_line(self, tmp_path: Path) -> None:
        path = tmp_path / "leads" / "leads.jsonl"
        crm = LocalFileCRM(str(path))
        record_id = await crm.push(make_verified_lead())
        assert record_id.startswith("local-")
        lines = path.read_text(encoding="utf-8").strip().splitlines()
        assert len(lines) == 1
        entry = json.loads(lines[0])
        assert entry["fields"]["Domain"] == "example.com"
        assert entry["record_id"] == record_id
        assert "pushed_at" in entry
