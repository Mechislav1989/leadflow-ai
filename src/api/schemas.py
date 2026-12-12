"""API request/response schemas."""

from __future__ import annotations

from pydantic import BaseModel, Field

from src.contracts import LeadSummary


class RunRequest(BaseModel):
    """Parameters for one pipeline run."""

    limit: int = Field(default=10, ge=1, le=100)
    dry_run: bool = False


class LeadListResponse(BaseModel):
    """Wrapper for the leads listing."""

    items: list[LeadSummary]
    count: int


__all__ = ["LeadListResponse", "LeadSummary", "RunRequest"]
