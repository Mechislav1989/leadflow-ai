"""Field mapping between VerifiedLead and Airtable columns."""

from __future__ import annotations

from typing import Any

from src.contracts import VerifiedLead


def to_airtable_fields(lead: VerifiedLead) -> dict[str, Any]:
    """Map a verified lead to Airtable columns (see README for table schema)."""
    q = lead.qualification
    return {
        "Company": lead.company.name or lead.company.candidate.domain,
        "Domain": lead.company.candidate.domain,
        "Website": str(lead.company.candidate.url),
        "Platform": lead.company.platform.value,
        "Score": q.score,
        "Reason": q.reasons[0] if q.reasons else "",
        "Status": lead.status.value,
        "Evidence": " | ".join(item.claim for item in q.evidence)[:1000],
        "Missing Info": " | ".join(q.missing_information)[:1000],
    }
