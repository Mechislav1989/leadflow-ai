"""Exception hierarchy. Modules raise only their own LeadFlowError subclass."""

from __future__ import annotations


class LeadFlowError(Exception):
    """Base class for all LeadFlow errors."""


class PipelineBusyError(LeadFlowError):
    """Another pipeline run is already in progress (single-run lock)."""


class ConfigError(LeadFlowError):
    """Invalid configuration (e.g. LLM_PROVIDER=openrouter without a key)."""


class DiscoveryError(LeadFlowError):
    """Failed to discover candidates (seed file, search backend)."""


class EnrichmentError(LeadFlowError):
    """Failed to enrich a candidate (unreachable main page)."""


class QualificationError(LeadFlowError):
    """Qualifier returned invalid output after retries."""


class OutreachError(LeadFlowError):
    """Outreach draft generation failed after retries."""


class VerificationError(LeadFlowError):
    """Verification layer failed (e.g. repository unavailable)."""


class StorageError(LeadFlowError):
    """Database operation failed."""


class CRMError(LeadFlowError):
    """CRM (Airtable / local file) push failed."""
