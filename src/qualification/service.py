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
            try:
                raw = await self._completion(prompt)
            except ValueError as e:
                # Empty completion content (raised by the shared
                # completion fn): often a one-off provider quirk, so
                # it consumes the retry budget like invalid JSON. A
                # persistent failure still ends in QualificationError.
                last_error = e
                logger.warning(
                    "qualification_empty_completion",
                    extra={"domain": domain, "attempt": attempt, "err": str(e)[:200]},
                )
                continue
            except Exception as e:
                # Provider/transport errors (401, 402, 400, exhausted
                # retries) must surface as a domain error, not escape
                # through asyncio.gather and kill the run.
                raise QualificationError(
                    f"LLM call failed for {domain}: {type(e).__name__}: {e}"
                ) from e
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
            f"LLM produced no usable output for {domain} "
            f"after {_MAX_ATTEMPTS} attempts: {last_error}"
        ) from last_error


def _validate(data: Any) -> LeadQualification:
    """Validate parsed JSON into a LeadQualification (score may arrive as float).

    LLM output is normalized BEFORE validation: cosmetic violations
    (overlong strings, surplus list items) are trimmed instead of
    failing the whole call — an LLM that quotes a 400-character excerpt
    still produced a usable verdict. Semantic violations (score out of
    range, fabricated URLs) keep failing validation and trigger the
    regular retry.
    """
    if isinstance(data, dict):
        data = _normalize(data)
        score = data.get("score")
        if isinstance(score, float) and score.is_integer():
            data = {**data, "score": int(score)}
    return LeadQualification.model_validate(data)


#: Field length limits mirrored from contracts.LeadQualification — the
#: normalization target for overlong LLM strings (claim / excerpt / reason).
_MAX_ITEM_LENGTH = 300
_MAX_LIST_ITEMS = 10


def _normalize(data: dict[str, Any]) -> dict[str, Any]:
    """Trim cosmetic schema violations in a copy of the LLM output.

    - every string value is cut to ``_MAX_ITEM_LENGTH`` characters
    (claim / excerpt / reason / missing-info text);
    - reasons / evidence / missing_information lists are cut to
    ``_MAX_LIST_ITEMS`` items; non-string / non-object entries drop out.
    """
    # a mutable holder so the nested helpers can flag changes without
    # nonlocal assignments that linters consider dead
    changed = {"yes": False}

    def cut(value: str) -> str:
        if len(value) > _MAX_ITEM_LENGTH:
            changed["yes"] = True
            return value[:_MAX_ITEM_LENGTH]
        return value

    def cut_str_list(items: Any) -> Any:
        if not isinstance(items, list):
            return items
        kept = [cut(item) for item in items if isinstance(item, str)]
        if len(kept) > _MAX_LIST_ITEMS:
            changed["yes"] = True
            return kept[:_MAX_LIST_ITEMS]
        return kept

    result = dict(data)
    for key in ("reasons", "missing_information"):
        if key in result:
            result[key] = cut_str_list(result[key])
    evidence = result.get("evidence")
    if isinstance(evidence, list):
        trimmed: list[Any] = []
        for item in evidence:
            if not isinstance(item, dict):
                changed["yes"] = True
                continue
            trimmed.append({k: cut(v) if isinstance(v, str) else v for k, v in item.items()})
        if len(trimmed) > _MAX_LIST_ITEMS:
            changed["yes"] = True
            trimmed = trimmed[:_MAX_LIST_ITEMS]
        result["evidence"] = trimmed
    if changed["yes"]:
        logger.warning(
            "qualification_output_normalized",
            extra={"err": "overlong strings or surplus items trimmed"},
        )
    return result
