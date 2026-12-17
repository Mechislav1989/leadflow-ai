"""CRM tests: field mapping, Airtable retry, local JSONL fallback."""

from __future__ import annotations

import json
from collections.abc import Iterable
from pathlib import Path

import pytest
from src.contracts import OutreachDraft
from src.crm.airtable_client import AirtableCRMClient
from src.crm.local_client import LocalFileCRM
from src.crm.mapping import to_airtable_fields
from src.exceptions import CRMError
from src.resilience import RetryPolicy

from tests.conftest import FakeHTTPError, make_verified_lead

_FAST_RETRY = RetryPolicy(attempts=3, initial_wait=0.0, max_wait=0.0)


def _draft() -> OutreachDraft:
    return OutreachDraft(
        subject="Automation idea for Test Shop",
        body="Hi Test Shop team, ...",
        generated_by="template",
    )


class FakeAirtableTable:
    """Airtable table stub with scripted responses / failures."""

    def __init__(
        self,
        results: list[object] | None = None,
        records: list[dict[str, object]] | None = None,
    ) -> None:
        self._results = list(results or [{"id": "rec-ok"}])
        self._records = list(records or [])
        self.calls = 0
        self.deleted: list[str] = []

    def create(self, fields: dict[str, object]) -> dict[str, object]:
        """Pop the next scripted result (a dict record or an exception)."""
        self.calls += 1
        result = self._results.pop(0)
        if isinstance(result, Exception):
            raise result
        return result  # type: ignore[return-value]

    def all(self, **options: object) -> list[dict[str, object]]:
        """Existing records (for delete_all)."""
        return [dict(record) for record in self._records]

    def batch_delete(self, record_ids: Iterable[str]) -> list[dict[str, object]]:
        """Record the deleted ids (for delete_all)."""
        ids = list(record_ids)
        self.deleted.extend(ids)
        return [{"id": record_id, "deleted": True} for record_id in ids]


class TestMapping:
    def test_all_fields_present(self) -> None:
        lead = make_verified_lead()
        fields = to_airtable_fields(lead, _draft())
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
            "Source Query",
            "Contact Email",
            "Draft By",
            "Outreach Subject",
            "Outreach Body",
        }
        assert fields["Domain"] == "example.com"
        assert fields["Platform"] == "shopify"
        assert fields["Score"] == 80
        assert fields["Draft By"] == "template"
        assert fields["Outreach Subject"] == "Automation idea for Test Shop"
        assert fields["Contact Email"] == ""  # no email by default

    def test_contact_email_mapped_when_present(self) -> None:
        lead = make_verified_lead()
        lead = lead.model_copy(
            update={"company": lead.company.model_copy(update={"contact_email": "info@shop.com"})}
        )
        assert to_airtable_fields(lead)["Contact Email"] == "info@shop.com"

    def test_draft_fields_empty_without_draft(self) -> None:
        fields = to_airtable_fields(make_verified_lead())
        assert fields["Outreach Subject"] == ""
        assert fields["Draft By"] == ""

    def test_company_falls_back_to_domain(self) -> None:
        lead = make_verified_lead()
        lead = lead.model_copy(update={"company": lead.company.model_copy(update={"name": None})})
        assert to_airtable_fields(lead)["Company"] == "example.com"


class TestAirtableClient:
    async def test_push_success(self) -> None:
        table = FakeAirtableTable([{"id": "rec-123", "fields": {}}])
        client = AirtableCRMClient(table, retry_policy=_FAST_RETRY)
        record_id = await client.push(make_verified_lead())
        assert record_id == "rec-123"
        assert table.calls == 1

    async def test_retry_on_429_then_success(self) -> None:
        table = FakeAirtableTable(
            [FakeHTTPError(429), FakeHTTPError(429), {"id": "rec-after-retry"}]
        )
        client = AirtableCRMClient(table, retry_policy=_FAST_RETRY)
        record_id = await client.push(make_verified_lead())
        assert record_id == "rec-after-retry"
        assert table.calls == 3

    async def test_gives_up_after_three_attempts(self) -> None:
        table = FakeAirtableTable([FakeHTTPError(429)] * 3)
        client = AirtableCRMClient(table, retry_policy=_FAST_RETRY)
        with pytest.raises(CRMError):
            await client.push(make_verified_lead())
        assert table.calls == 3

    async def test_no_retry_on_400(self) -> None:
        table = FakeAirtableTable([FakeHTTPError(400)])
        client = AirtableCRMClient(table, retry_policy=_FAST_RETRY)
        with pytest.raises(CRMError):
            await client.push(make_verified_lead())
        assert table.calls == 1  # client errors are not transient

    async def test_select_option_422_is_actionable(self) -> None:
        """A missing select option (e.g. Platform='woocommerce') must
        tell the user to fix it in the Airtable UI, not dump raw HTTP."""
        body = (
            '{"error": {"type": "INVALID_MULTIPLE_CHOICE_OPTIONS", '
            "'message': 'Insufficient permissions to create new "
            'select option ""woocommerce""\'}}'
        )
        table = FakeAirtableTable([FakeHTTPError(422, body=body)])
        client = AirtableCRMClient(table, retry_policy=_FAST_RETRY)
        with pytest.raises(CRMError) as excinfo:
            await client.push(make_verified_lead())
        message = str(excinfo.value)
        assert "select field rejected the value 'woocommerce'" in message
        assert "add that option" in message
        assert "cannot create select options" in message
        assert table.calls == 1

    async def test_other_422_keeps_the_raw_error(self) -> None:
        """Only the select-option failure gets the hint; a different
        422 (e.g. unknown field name) keeps its raw message."""
        table = FakeAirtableTable(
            [FakeHTTPError(422, body='{"error": {"type": "UNKNOWN_FIELD_NAMES"}}')]
        )
        client = AirtableCRMClient(table, retry_policy=_FAST_RETRY)
        with pytest.raises(CRMError) as excinfo:
            await client.push(make_verified_lead())
        message = str(excinfo.value)
        assert message.startswith("Airtable push failed for example.com")
        assert "select field rejected" not in message

    async def test_delete_all_removes_every_record(self) -> None:
        table = FakeAirtableTable(records=[{"id": "rec-1"}, {"id": "rec-2"}])
        client = AirtableCRMClient(table, retry_policy=_FAST_RETRY)
        assert await client.delete_all() == 2
        assert table.deleted == ["rec-1", "rec-2"]

    async def test_delete_all_on_empty_table(self) -> None:
        table = FakeAirtableTable()
        client = AirtableCRMClient(table, retry_policy=_FAST_RETRY)
        assert await client.delete_all() == 0
        assert table.deleted == []

    async def test_delete_all_failure_raises_crm_error(self) -> None:
        class ExplodingTable(FakeAirtableTable):
            def all(self, **options: object) -> list[dict[str, object]]:
                raise FakeHTTPError(500)

        table = ExplodingTable()
        client = AirtableCRMClient(table, retry_policy=_FAST_RETRY)
        with pytest.raises(CRMError, match="delete-all failed"):
            await client.delete_all()


class TestLocalFileCRM:
    async def test_writes_jsonl_line_with_draft(self, tmp_path: Path) -> None:
        path = tmp_path / "leads" / "leads.jsonl"
        crm = LocalFileCRM(str(path))
        record_id = await crm.push(make_verified_lead(), _draft())
        assert record_id.startswith("local-")
        lines = path.read_text(encoding="utf-8").strip().splitlines()
        assert len(lines) == 1
        entry = json.loads(lines[0])
        assert entry["fields"]["Domain"] == "example.com"
        assert entry["fields"]["Outreach Subject"] == "Automation idea for Test Shop"
        assert entry["record_id"] == record_id
        assert "pushed_at" in entry
