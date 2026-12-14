"""LLM-based qualifier: strict JSON output, one retry, then QualificationError."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from src.contracts import EnrichedCompany, LeadQualification, LLMCompletionFn
from src.exceptions import QualificationError
from src.logging_conf import get_logger

logger = get_logger(__name__)

_MAX_ATTEMPTS = 2
_PROMPT_PATH = Path(__file__).parent / "prompt.txt"
_DATA_OPEN = "<<<COMPANY_DATA"
_DATA_CLOSE = "COMPANY_DATA>>>"


def _sanitize(payload: str) -> str:
    """Neutralize injected marker sequences inside untrusted company data."""
    return payload.replace(_DATA_OPEN, "<<<[COMPANY_DATA]").replace(
        _DATA_CLOSE, "[COMPANY_DATA]>>>"
    )


class LLMQualifier:
    """Qualifier implementation backed by an OpenAI-compatible LLM API.

    The LLM call itself is injected as an async ``completion`` function
    (see LLMCompletionFn in contracts), which keeps this class testable
    without network access or SDK mocks.
    """

    def __init__(
        self,
        completion: LLMCompletionFn,
        model: str,
        prompt_path: Path = _PROMPT_PATH,
    ) -> None:
        self._completion = completion
        self._model = model
        self._prompt_template = prompt_path.read_text(encoding="utf-8")

    async def qualify(self, company: EnrichedCompany) -> LeadQualification:
        """Return a validated qualification or raise QualificationError."""
        # replace(), not .format(): the prompt template contains literal
        # JSON braces that str.format() would treat as replacement fields
        payload = _sanitize(company.model_dump_json(indent=2))
        prompt = self._prompt_template.replace("{company_json}", payload)
        domain = company.candidate.domain
        last_error: Exception | None = None

        for attempt in range(1, _MAX_ATTEMPTS + 1):
            raw = await self._completion(prompt)
            try:
                data = json.loads(raw)
                result = _validate(data)
            except (json.JSONDecodeError, ValidationError, ValueError) as e:
                last_error = e
                logger.warning(
                    "qualification_invalid_output",
                    extra={"domain": domain, "attempt": attempt, "err": str(e)[:200]},
                )
                continue
            logger.info(
                "qualification_ok",
                extra={
                    "domain": domain,
                    "score": result.score,
                    "is_qualified": result.is_qualified,
                },
            )
            return result

        raise QualificationError(
            f"LLM returned invalid output for {domain} after {_MAX_ATTEMPTS} attempts: {last_error}"
        ) from last_error


def _validate(data: Any) -> LeadQualification:
    """Validate parsed JSON into a LeadQualification (score may arrive as float)."""
    if isinstance(data, dict):
        score = data.get("score")
        if isinstance(score, float) and score.is_integer():
            data = {**data, "score": int(score)}
    return LeadQualification.model_validate(data)
