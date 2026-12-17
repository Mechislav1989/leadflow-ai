"""Outreach tests: template writer, LLM writer, CRM payload with drafts."""

from __future__ import annotations

import json

import pytest
from src.contracts import OutreachDraft
from src.exceptions import OutreachError
from src.outreach.service import LLMOutreachWriter, TemplateOutreachWriter

from tests.conftest import make_verified_lead

VALID_DRAFT = {
    "subject": "Automation for your Shopify store",
    "body": "Hi Test Shop team, I saw your catalog of ~12 products...",
}


class ScriptedCompletion:
    """Async completion stub returning a scripted sequence of strings."""

    def __init__(self, responses: list[str]) -> None:
        self._responses = list(responses)
        self.prompts: list[str] = []

    async def __call__(self, prompt: str) -> str:
        self.prompts.append(prompt)
        return self._responses.pop(0)


class TestTemplateOutreachWriter:
    async def test_draft_references_concrete_facts(self) -> None:
        writer = TemplateOutreachWriter()
        draft = await writer.draft(make_verified_lead())
        assert draft.generated_by == "template"
        assert "Test Shop" in draft.subject
        assert "example.com" in draft.body
        assert "Shopify" in draft.body  # platform fact
        assert "12" in draft.body  # catalog fact
        assert draft.body.endswith("Best regards")

    async def test_draft_is_deterministic(self) -> None:
        writer = TemplateOutreachWriter()
        first = await writer.draft(make_verified_lead())
        second = await writer.draft(make_verified_lead())
        assert first == second

    async def test_draft_falls_back_to_domain_without_name(self) -> None:
        writer = TemplateOutreachWriter()
        lead = make_verified_lead()
        lead = lead.model_copy(update={"company": lead.company.model_copy(update={"name": None})})
        draft = await writer.draft(lead)
        assert "example.com" in draft.subject


class TestLLMOutreachWriter:
    async def test_happy_path(self) -> None:
        completion = ScriptedCompletion([json.dumps(VALID_DRAFT)])
        writer = LLMOutreachWriter(completion, model="gpt-test")
        draft = await writer.draft(make_verified_lead())
        assert isinstance(draft, OutreachDraft)
        assert draft.subject == VALID_DRAFT["subject"]
        assert draft.generated_by == "llm:gpt-test"

    async def test_prompt_isolation_markers(self) -> None:
        completion = ScriptedCompletion([json.dumps(VALID_DRAFT)])
        writer = LLMOutreachWriter(completion, model="gpt-test")
        await writer.draft(make_verified_lead())
        prompt = completion.prompts[0]
        assert prompt.count("<<<LEAD_DATA") == 2  # instructions + real marker
        block = prompt[prompt.rfind("<<<LEAD_DATA") : prompt.rfind("LEAD_DATA>>>")]
        assert "example.com" in block
        # raw HTML / unverifiable text is NOT sent to the writer
        assert "raw_text_excerpt" not in block
        assert "untrusted third-party website" in prompt
        # the internal score must never leak into a client email
        assert "score" not in block

    async def test_prompt_restricts_product_claims_to_two_capabilities(self) -> None:
        """The LLM used to invent features; the prompt now pins the story.

        Only two product capabilities may ever appear: orders in one
        place and automatic customer notifications (seen in production
        drafts: "flags high-value orders", "syncs customer data").
        """
        completion = ScriptedCompletion([json.dumps(VALID_DRAFT)])
        writer = LLMOutreachWriter(completion, model="gpt-test")
        await writer.draft(make_verified_lead())
        prompt = completion.prompts[0]
        assert "ONLY these two" in prompt
        assert "one place" in prompt or "one dashboard" in prompt
        assert "automatic notifications" in prompt
        assert "Never" in prompt and "other features" in prompt

    async def test_template_states_only_verifiable_facts(self) -> None:
        writer = TemplateOutreachWriter()
        draft = await writer.draft(make_verified_lead())
        # the chat widget is mentioned as a verifiable on-page fact,
        # with NO invented claims about how its orders are processed
        assert "chat widget is available" in draft.body
        assert "handled manually" not in draft.body
        assert "several hours" not in draft.body
        assert "score" not in draft.body

    async def test_template_subject_survives_huge_name(self) -> None:
        """A 200-char SEO title cannot overflow the draft (ADR-009)."""
        lead = make_verified_lead()
        huge_name = "Very Long SEO Title " * 10  # 200 chars
        lead = lead.model_copy(
            update={"company": lead.company.model_copy(update={"name": huge_name})}
        )
        writer = TemplateOutreachWriter()
        draft = await writer.draft(lead)
        assert len(draft.subject) <= 200
        assert draft.subject.startswith("Automation idea for Very Long SEO Title")

    async def test_invalid_json_retried_then_raises(self) -> None:
        completion = ScriptedCompletion(["nope", "still nope"])
        writer = LLMOutreachWriter(completion, model="gpt-test")
        with pytest.raises(OutreachError, match=r"example\.com"):
            await writer.draft(make_verified_lead())
        assert len(completion.prompts) == 2

    async def test_extra_fields_in_response_are_ignored(self) -> None:
        payload = {**VALID_DRAFT, "score": 100, "extra": "junk"}
        completion = ScriptedCompletion([json.dumps(payload)])
        writer = LLMOutreachWriter(completion, model="gpt-test")
        draft = await writer.draft(make_verified_lead())
        assert draft.subject == VALID_DRAFT["subject"]
