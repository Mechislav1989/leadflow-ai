"""Field mapping between VerifiedLead and Airtable columns."""

from __future__ import annotations

from typing import Any

from src.contracts import OutreachDraft, VerifiedLead


def to_airtable_fields(lead: VerifiedLead, draft: OutreachDraft | None = None) -> dict[str, Any]:
    """Map a verified lead (and its outreach draft) to Airtable columns."""
    q = lead.qualification
    fields: dict[str, Any] = {
        "Company": lead.company.name or lead.company.candidate.domain,
        "Domain": lead.company.candidate.domain,
        "Website": str(lead.company.candidate.url),
        "Platform": lead.company.platform.value,
        "Score": q.score,
        "Reason": q.reasons[0] if q.reasons else "",
        "Status": lead.status.value,
        "Evidence": " | ".join(item.claim for item in q.evidence)[:1000],
        "Missing Info": " | ".join(q.missing_information)[:1000],
        "Source Query": lead.company.candidate.source_query or "",
        "Contact Email": lead.company.contact_email or "",
        "Draft By": "",
        "Outreach Subject": "",
        "Outreach Body": "",
    }
    if draft is not None:
        fields["Draft By"] = draft.generated_by
        fields["Outreach Subject"] = draft.subject
        fields["Outreach Body"] = draft.body
    return fields
