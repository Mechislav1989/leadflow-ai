"""Seed file loading: one URL per line, '#' starts a comment."""

from __future__ import annotations

from pathlib import Path

from pydantic import ValidationError

from src.contracts import Candidate, DiscoverySource, domain_from_url, utcnow
from src.exceptions import DiscoveryError
from src.logging_conf import get_logger

logger = get_logger(__name__)


def load_seeds(path: str) -> list[Candidate]:
    """Read candidate URLs from a seed file.

    One URL per line, '#' starts a comment. Invalid lines are skipped
    with a warning; a missing or empty file raises DiscoveryError.
    """
    file = Path(path)
    try:
        content = file.read_text(encoding="utf-8")
    except OSError as e:
        raise DiscoveryError(f"cannot read seed file {path}: {e}") from e

    now = utcnow()
    candidates: list[Candidate] = []
    seen: set[str] = set()
    for line_no, raw_line in enumerate(content.splitlines(), start=1):
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        try:
            candidate = Candidate(
                url=line,
                domain=domain_from_url(line),
                discovered_via=DiscoverySource.SEED,
                discovered_at=now,
            )
        except (ValueError, ValidationError) as e:
            logger.warning("seed_invalid_url", extra={"line": line_no, "err": str(e)[:200]})
            continue
        if candidate.domain in seen:
            logger.info("seed_duplicate", extra={"domain": candidate.domain})
            continue
        seen.add(candidate.domain)
        candidates.append(candidate)

    if not candidates:
        raise DiscoveryError(f"seed file {path} contains no valid URLs")
    logger.info("seeds_loaded", extra={"path": path, "count": len(candidates)})
    return candidates
