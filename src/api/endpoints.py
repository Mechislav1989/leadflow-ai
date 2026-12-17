from fastapi import APIRouter, Depends, HTTPException, Query

from src.api.dependencies import get_lead_repo, get_orchestrator
from src.api.schemas import LeadListResponse, RunRequest
from src.contracts import LeadRepository, VerificationStatus
from src.exceptions import PipelineBusyError
from src.pipeline.orchestrator import PipelineOrchestrator, RunResult

router = APIRouter()


@router.get("/health")
async def health() -> dict[str, str]:
    """Liveness probe."""
    return {"status": "ok"}


@router.post("/pipeline/run", response_model=RunResult)
async def run_pipeline(
    orchestrator: PipelineOrchestrator = Depends(get_orchestrator),
    body: RunRequest = RunRequest(),
) -> RunResult:
    """Trigger one pipeline run (409 if a run is already in progress)."""
    try:
        return await orchestrator.run(limit=body.limit, dry_run=body.dry_run)
    except PipelineBusyError as e:
        raise HTTPException(status_code=409, detail=str(e)) from e


@router.get("/leads", response_model=LeadListResponse)
async def list_leads(
    repo: LeadRepository = Depends(get_lead_repo),
    status: str | None = Query(default=None),
    limit: int = Query(default=20, ge=1, le=200),
) -> LeadListResponse:
    """List recently stored leads, optionally filtered by status."""
    parsed_status: VerificationStatus | None = None
    if status is not None:
        try:
            parsed_status = VerificationStatus(status)
        except ValueError as e:
            raise HTTPException(status_code=422, detail=f"unknown status: {status}") from e
    items = await repo.list_recent(limit=limit, status=parsed_status)
    return LeadListResponse(items=items, count=len(items))
