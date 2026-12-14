from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from src.contracts import LLMCompletionFn, OutreachDraft, Platform, VerifiedLead
from src.exceptions import OutreachError
from src.logging_conf import get_logger

logger = get_logger(__name__)

_MAX_ATTEMPTS = 2
_PROMPT_PATH = Path(__file__).parent / "prompt.txt"
_DATA_OPEN = "<<<LEAD_DATA"
_DATA_CLOSE = "LEAD_DATA>>>"


def _sanitize(payload: str) -> str:
    """Neutralize injected marker sequences inside untrusted lead data."""
    return payload.replace(_DATA_OPEN, "<<<[LEAD_DATA]").replace(_DATA_CLOSE, "[LEAD_DATA]>>>")


class _DraftPayload(BaseModel):
    """Strict shape of the LLM response."""

    model_config = ConfigDict(frozen=True)

    subject: str = Field(min_length=1, max_length=200)
    body: str = Field(min_length=1, max_length=4000)


class LLMOutreachWriter:
    """OutreachWriter backed by an OpenAI-compatible LLM API."""

    def __init__(
        self,
        completion: LLMCompletionFn,
        model: str,
        prompt_path: Path = _PROMPT_PATH,
    ) -> None:
        self._completion = completion
        self._model = model
        self._prompt_template = prompt_path.read_text(encoding="utf-8")

    async def draft(self, lead: VerifiedLead) -> OutreachDraft:
        """Return a validated draft or raise OutreachError."""
        # only the fields the writer needs, not the whole payload
        lead_data = _lead_data(lead)
        payload = _sanitize(json.dumps(lead_data, ensure_ascii=False, indent=2))
        prompt = self._prompt_template.replace("{lead_json}", payload)
        domain = lead.company.candidate.domain
        last_error: Exception | None = None

        for attempt in range(1, _MAX_ATTEMPTS + 1):
            raw = await self._completion(prompt)
            try:
                parsed = _DraftPayload.model_validate(json.loads(raw))
            except (json.JSONDecodeError, ValidationError, ValueError) as e:
                last_error = e
                logger.warning(
                    "outreach_invalid_output",
                    extra={"domain": domain, "attempt": attempt, "err": str(e)[:200]},
                )
                continue
            draft = OutreachDraft(
                subject=parsed.subject, body=parsed.body, generated_by=f"llm:{self._model}"
            )
            logger.info("outreach_ok", extra={"domain": domain, "by": draft.generated_by})
            return draft

        raise OutreachError(
            f"LLM returned invalid outreach draft for {domain} "
            f"after {_MAX_ATTEMPTS} attempts: {last_error}"
        ) from last_error


class TemplateOutreachWriter:
    """Deterministic outreach writer for the offline demo mode."""

    async def draft(self, lead: VerifiedLead) -> OutreachDraft:
        """Build a draft from enrichment signals (no network)."""
        data = _lead_data(lead)
        subject = f"Automation idea for {data['name']}"
        facts: list[str] = [f"your store runs on {data['platform']}"]
        if data["catalog_size"]:
            facts.append(f"~{data['catalog_size']} products in the catalog")
        if data["has_chat_widget"]:
            facts.append("orders from the chat widget are likely handled manually")
        body = (
            f"Hi {data['name']} team,\n\n"
            f"I was looking at {data['domain']} — {' and '.join(facts)}. "
            "That usually means order processing, follow-ups and CRM updates "
            "eat hours of your team's time every week.\n\n"
            "We build lightweight automation for small e-commerce teams: "
            "orders flow into one place, customers get automatic updates, "
            "and nothing is copy-pasted by hand. For a store of your size "
            "this typically saves several hours per day.\n\n"
            "Would a 15-minute call next week make sense to see what it "
            "could look like for you?\n\n"
            "Best regards"
        )
        logger.info("outreach_ok", extra={"domain": data["domain"], "by": "template"})
        return OutreachDraft(subject=subject, body=body, generated_by="template")


def _lead_data(lead: VerifiedLead) -> dict[str, Any]:
    """The minimal verified facts the writer may reference (no raw HTML)."""
    company = lead.company
    return {
        "name": company.name or company.candidate.domain,
        "domain": company.candidate.domain,
        "platform": _PLATFORM_LABELS.get(company.platform, company.platform.value),
        "catalog_size": company.estimated_catalog_size,
        "has_chat_widget": company.has_chat_widget,
        "score": lead.qualification.score,
    }


_PLATFORM_LABELS: dict[Platform, str] = {
    Platform.SHOPIFY: "Shopify",
    Platform.WOOCOMMERCE: "WooCommerce",
    Platform.CUSTOM: "a custom platform",
}
