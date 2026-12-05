from uuid import UUID

from fastapi import APIRouter, Depends, Query, status
from sqlalchemy.orm import Session

from app.ai.embeddings import EmbeddingService
from app.ai.llm_service import LLMService
from app.db import get_db
from app.dependencies.actor import Actor, get_current_actor
from app.dependencies.rag import (
    get_document_repository,
    get_draft_repository,
    get_embedding_service,
)
from app.repositories.document_repository import DocumentRepository
from app.repositories.draft_repository import DraftRepository
from app.repositories.event_repository import EventRepository
from app.schemas.common import ErrorResponse
from app.schemas.draft import ProcessEventResponse
from app.schemas.extraction import RunResponse
from app.schemas.lead import EventListResponse, LeadEventSummary
from app.services.extraction_service import ExtractionService
from app.services.processing_service import ProcessingService
from app.services.review_service import ReviewService

router = APIRouter(tags=["extraction"])
event_repository = EventRepository()


@router.get(
    "/events",
    response_model=EventListResponse,
    summary="List inbound events (optionally filtered by identity_conflict)",
)
def list_events(
    limit: int = Query(default=20, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
    identity_conflict: bool | None = Query(default=None),
    _actor: Actor = Depends(get_current_actor),
    db: Session = Depends(get_db),
) -> EventListResponse:
    """Return paginated event summaries without exposing raw source payloads."""
    items, total = event_repository.list_events(
        db,
        limit=limit,
        offset=offset,
        identity_conflict=identity_conflict,
    )
    return EventListResponse(
        items=[LeadEventSummary.model_validate(item) for item in items],
        total=total,
        limit=limit,
        offset=offset,
    )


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
    _actor: Actor = Depends(get_current_actor),
    db: Session = Depends(get_db),
    llm_service: LLMService = Depends(get_llm_service),
) -> RunResponse:
    """Run Gemini structured extraction and deterministic qualification for an inbound event."""
    service = ExtractionService(llm_service=llm_service)
    run = service.extract_event(db, event_id)
    return RunResponse.model_validate(run)


@router.post(
    "/events/{event_id}/process",
    response_model=ProcessEventResponse,
    status_code=status.HTTP_200_OK,
    responses={
        404: {"model": ErrorResponse},
        409: {"model": ErrorResponse},
        502: {"model": ErrorResponse},
        503: {"model": ErrorResponse},
    },
    summary="Run end-to-end extraction, RAG retrieval, and grounded draft generation",
)
def process_event(
    event_id: UUID,
    _actor: Actor = Depends(get_current_actor),
    db: Session = Depends(get_db),
    llm_service: LLMService = Depends(get_llm_service),
    embedding_service: EmbeddingService = Depends(get_embedding_service),
    doc_repo: DocumentRepository = Depends(get_document_repository),
    draft_repo: DraftRepository = Depends(get_draft_repository),
) -> ProcessEventResponse:
    """Execute extraction -> active knowledge retrieval -> pending draft creation."""
    processing = ProcessingService(
        doc_repo=doc_repo,
        draft_repo=draft_repo,
        llm_service=llm_service,
        embedding_service=embedding_service,
    )
    result = processing.process_event(db, event_id)
    review_service = ReviewService(draft_repo=draft_repo, doc_repo=doc_repo)
    draft_detail = review_service.get_draft_detail(db, result.draft.id)
    return ProcessEventResponse(
        run_id=result.run.id,
        draft_id=result.draft.id,
        run=RunResponse.model_validate(result.run),
        draft=draft_detail,
        abstained=result.abstained,
        clarification_needed=result.clarification_needed,
    )


@router.get(
    "/runs/{run_id}",
    response_model=RunResponse,
    responses={404: {"model": ErrorResponse}},
    summary="Get extraction run details",
)
def get_run(
    run_id: UUID,
    _actor: Actor = Depends(get_current_actor),
    db: Session = Depends(get_db),
) -> RunResponse:
    """Return run state, validated extraction, safe error code, and latency."""
    service = ExtractionService()
    run = service.get_run(db, run_id)
    return RunResponse.model_validate(run)
