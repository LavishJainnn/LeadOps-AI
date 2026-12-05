from uuid import UUID

from fastapi import APIRouter, Depends, status
from sqlalchemy.orm import Session

from app.ai.llm_service import LLMService
from app.db import get_db
from app.schemas.common import ErrorResponse
from app.schemas.extraction import RunResponse
from app.services.extraction_service import ExtractionService

router = APIRouter(tags=["extraction"])


def get_llm_service() -> LLMService:
    """Dependency provider for LLMService (easily overridden in tests)."""
    return LLMService()


@router.post(
    "/events/{event_id}/extract",
    response_model=RunResponse,
    status_code=status.HTTP_200_OK,
    responses={
        404: {"model": ErrorResponse},
        409: {"model": ErrorResponse},
        502: {"model": ErrorResponse},
        503: {"model": ErrorResponse},
    },
    summary="Extract structured lead requirements for an event",
)
def extract_event_requirements(
    event_id: UUID,
    db: Session = Depends(get_db),
    llm_service: LLMService = Depends(get_llm_service),
) -> RunResponse:
    """Run Gemini structured extraction and deterministic qualification for an inbound event."""
    service = ExtractionService(llm_service=llm_service)
    run = service.extract_event(db, event_id)
    return RunResponse.model_validate(run)


@router.get(
    "/runs/{run_id}",
    response_model=RunResponse,
    responses={404: {"model": ErrorResponse}},
    summary="Get extraction run details",
)
def get_run(
    run_id: UUID,
    db: Session = Depends(get_db),
) -> RunResponse:
    """Return run state, validated extraction, safe error code, and latency."""
    service = ExtractionService()
    run = service.get_run(db, run_id)
    return RunResponse.model_validate(run)
