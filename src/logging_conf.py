"""Logging setup: module loggers, human-readable console output to stderr.

The formatter appends selected ``extra`` fields so the demo log is
self-explanatory (e.g. ``lead_rejected [domain=rbtnk.com reasons=[...]]``).
"""

from __future__ import annotations

import logging

_FORMAT = "%(asctime)s %(levelname)-7s %(name)s: %(message)s"
_EXTRA_KEYS = (
    # lead / domain state
    "domain",
    "status",
    "platform",
    "score",
    "is_qualified",
    "reasons",
    "run_id",
    # errors and retries
    "err",
    "label",
    "attempt",
    "delay_s",
    # discovery
    "query",
    "found",
    "queries_total",
    "queries_ok",
    "pool_target",
    "excluded_dropped",
    "excluded_total",
    "seeds_path",
    "returned",
    "from_search",
    "line",
    "provider",
    # pipeline counters
    "count",
    "candidates",
    "duplicates",
    "enriched",
    "qualified",
    "pushed",
    "total",
    "errors",
    "crm_retried",
    "cron",
    # enrichment / fetch details
    "url",
    "origin",
    "bytes",
    "charset",
    "handles",
    "name_len",
    "catalog_source",
    "has_contact_page",
    "has_email",
    "fetch_errors",
    # crm / outreach / misc
    "by",
    "record_id",
    "marker",
    "qualifier",
    "crm",
)


class ExtrasFormatter(logging.Formatter):
    """Appends structured ``extra`` fields to the plain console line."""

    def format(self, record: logging.LogRecord) -> str:
        """Format the record and append known extras, if any."""
        base = super().format(record)
        extras = {key: record.__dict__[key] for key in _EXTRA_KEYS if key in record.__dict__}
        if extras:
            joined = " ".join(f"{key}={value}" for key, value in extras.items())
            return f"{base} [{joined}]"
        return base


def setup_logging(level: str = "INFO") -> None:
    """Configure root logging once (idempotent)."""
    handler = logging.StreamHandler()
    handler.setFormatter(ExtrasFormatter(_FORMAT))
    root = logging.getLogger()
    root.handlers[:] = [handler]
    root.setLevel(getattr(logging, level.upper(), logging.INFO))


def get_logger(name: str) -> logging.Logger:
    """Return a module logger (use __name__ as the argument)."""
    return logging.getLogger(name)
