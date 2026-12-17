"""FastAPI dependency accessors for the runtime objects on app.state.

Endpoints stay free of wiring knowledge: they depend on these typed
accessors, which translate a missing runtime (lifespan not started)
into a clean 503 instead of an AttributeError traceback.
"""

from __future__ import annotations

from fastapi import HTTPException, Request

from src.contracts import LeadRepository
from src.pipeline.orchestrator import PipelineOrchestrator


def get_orchestrator(request: Request) -> PipelineOrchestrator:
    """The pipeline orchestrator installed by the lifespan."""
    orchestrator: PipelineOrchestrator | None = getattr(request.app.state, "orchestrator", None)
    if orchestrator is None:
        raise HTTPException(status_code=503, detail="runtime not initialized")
    return orchestrator


def get_lead_repo(request: Request) -> LeadRepository:
    """The lead repository installed by the lifespan."""
    repo: LeadRepository | None = getattr(request.app.state, "lead_repo", None)
    if repo is None:
        raise HTTPException(status_code=503, detail="runtime not initialized")
    return repo
