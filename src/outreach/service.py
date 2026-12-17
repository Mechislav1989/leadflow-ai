from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from src.contracts import LLMCompletionFn, OutreachDraft, OutreachWriter, Platform, VerifiedLead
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
            try:
                raw = await self._completion(prompt)
            except Exception as e:
                # Provider/transport errors must surface as a domain
                # error  , never escape through gather.
                raise OutreachError(f"LLM call failed for {domain}: {type(e).__name__}: {e}") from e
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
    """Deterministic outreach writer for the offline demo mode.

    Structurally safe  : the subject is built from a display
    name capped at 40 characters (domain when unknown), so even a
    200-character SEO title cannot overflow OutreachDraft limits and
    crash the run. Only verifiable facts are stated; no invented
    benefit numbers.
    """

    _DISPLAY_NAME_MAX = 40

    @classmethod
    def _display_name(cls, data: dict[str, Any]) -> str:
        """Short brand name for subject/greeting; domain when unknown."""
        name = str(data["name"]).strip() or str(data["domain"])
        return name[: cls._DISPLAY_NAME_MAX]

    async def draft(self, lead: VerifiedLead) -> OutreachDraft:
        """Build a draft from enrichment signals (no network, no LLM)."""
        data = _lead_data(lead)
        display = self._display_name(data)
        subject = f"Automation idea for {display}"
        facts: list[str] = [f"your store runs on {data['platform']}"]
        if data["catalog_size"]:
            facts.append(f"~{data['catalog_size']} products in the catalog")
        if data["has_chat_widget"]:
            # verifiable fact only: the widget is on the page — no
            # claims about how its orders are processed
            facts.append("a chat widget is available on the site")
        body = (
            f"Hi {display} team,\n\n"
            f"I was looking at {data['domain']} — {' and '.join(facts)}. "
            "In stores like that, order processing and customer follow-ups "
            "often take more manual work than they should.\n\n"
            "We build lightweight automation for small e-commerce teams: "
            "orders flow into one place, customers get automatic updates, "
            "and nothing is copy-pasted by hand.\n\n"
            "Would a 15-minute call next week make sense to see what it "
            "could look like for you?\n\n"
            "Best regards"
        )
        try:
            draft = OutreachDraft(subject=subject, body=body, generated_by="template")
        except ValidationError as e:
            # Belt and suspenders: the template must never crash a run.
            raise OutreachError(f"template draft invalid for {data['domain']}: {e}") from e
        logger.info("outreach_ok", extra={"domain": data["domain"], "by": "template"})
        return draft


class FallbackOutreachWriter:
    """LLM writer with the deterministic template as a safety net.

    The LLM draft is preferred; when the provider is unavailable (out
    of credits, wrong model id, outage) the template keeps the CRM
    push from stalling — an email goes out either way  .
    """

    def __init__(self, primary: OutreachWriter, fallback: OutreachWriter) -> None:
        self._primary = primary
        self._fallback = fallback

    async def draft(self, lead: VerifiedLead) -> OutreachDraft:
        """Try the primary writer; fall back to the template on failure."""
        domain = lead.company.candidate.domain
        try:
            return await self._primary.draft(lead)
        except OutreachError as e:
            logger.warning(
                "outreach_fallback_to_template",
                extra={"domain": domain, "err": str(e)[:200]},
            )
            return await self._fallback.draft(lead)


def _lead_data(lead: VerifiedLead) -> dict[str, Any]:
    """The minimal verified facts the writer may reference (no raw HTML).

    The internal qualification ``score`` is deliberately NOT included:
    it is our internal ranking and must never leak into a client email.
    """
    company = lead.company
    return {
        "name": company.name or company.candidate.domain,
        "domain": company.candidate.domain,
        "platform": _PLATFORM_LABELS.get(company.platform, company.platform.value),
        "catalog_size": company.estimated_catalog_size,
        "has_chat_widget": company.has_chat_widget,
    }


_PLATFORM_LABELS: dict[Platform, str] = {
    Platform.SHOPIFY: "Shopify",
    Platform.WOOCOMMERCE: "WooCommerce",
    Platform.CUSTOM: "a custom platform",
}
