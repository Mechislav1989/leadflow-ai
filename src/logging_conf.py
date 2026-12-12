"""Logging setup: module loggers, human-readable console output to stderr.

The formatter appends selected ``extra`` fields so the demo log is
self-explanatory (e.g. ``lead_rejected [domain=rbtnk.com reasons=[...]]``).
"""

from __future__ import annotations

import logging

_FORMAT = "%(asctime)s %(levelname)-7s %(name)s: %(message)s"
_EXTRA_KEYS = (
    "domain",
    "status",
    "platform",
    "score",
    "is_qualified",
    "err",
    "reasons",
    "run_id",
    "count",
    "found",
    "cron",
    "candidates",
    "enriched",
    "qualified",
    "pushed",
    "errors",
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
