from uuid import UUID

from fastapi import APIRouter, Depends, Query, status
from sqlalchemy.orm import Session

from app.db import get_db
from app.dependencies.actor import Actor, get_current_actor, resolve_actor_user_id
from app.dependencies.rag import get_document_repository, get_draft_repository
from app.repositories.document_repository import DocumentRepository
from app.repositories.draft_repository import DraftRepository
from app.schemas.common import ErrorResponse
from app.schemas.draft import (
    DraftExportResponse,
    DraftListResponse,
    DraftResponse,
    DraftReviewRequest,
    DraftStatus,
)
from app.services.review_service import ReviewService

router = APIRouter(prefix="/drafts", tags=["drafts"])


@router.get(
    "",
    response_model=DraftListResponse,
    summary="List drafts for the human review queue",
)
def list_drafts(
    limit: int = Query(default=20, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
    draft_status: DraftStatus | None = Query(default=None, alias="status"),
    lead_id: UUID | None = Query(default=None),
    _actor: Actor = Depends(get_current_actor),
    db: Session = Depends(get_db),
    draft_repo: DraftRepository = Depends(get_draft_repository),
    doc_repo: DocumentRepository = Depends(get_document_repository),
) -> DraftListResponse:
    """Return paginated drafts with supporting source citations and audit reviews."""
    service = ReviewService(draft_repo=draft_repo, doc_repo=doc_repo)
    items, total = service.list_drafts(
        db,
        limit=limit,
        offset=offset,
        status=draft_status,
        lead_id=lead_id,
    )
    return DraftListResponse(
        items=items,
        total=total,
        limit=limit,
        offset=offset,
    )


@router.get(
    "/{draft_id}",
    response_model=DraftResponse,
    responses={404: {"model": ErrorResponse}},
    summary="Get a single draft with supporting citations and review audit history",
)
def get_draft(
    draft_id: UUID,
    _actor: Actor = Depends(get_current_actor),
    db: Session = Depends(get_db),
    draft_repo: DraftRepository = Depends(get_draft_repository),
    doc_repo: DocumentRepository = Depends(get_document_repository),
) -> DraftResponse:
    """Return draft body, lead context, cited excerpts, and immutable review records."""
    service = ReviewService(draft_repo=draft_repo, doc_repo=doc_repo)
    return service.get_draft_detail(db, draft_id)


@router.post(
    "/{draft_id}/review",
    response_model=DraftResponse,
    status_code=status.HTTP_200_OK,
    responses={
        403: {"model": ErrorResponse},
        404: {"model": ErrorResponse},
        409: {"model": ErrorResponse},
        422: {"model": ErrorResponse},
    },
    summary="Approve, edit-and-approve, or reject a pending draft",
)
def review_draft(
    draft_id: UUID,
    payload: DraftReviewRequest,
    actor: Actor = Depends(get_current_actor),
    db: Session = Depends(get_db),
    draft_repo: DraftRepository = Depends(get_draft_repository),
    doc_repo: DocumentRepository = Depends(get_document_repository),
) -> DraftResponse:
    """Apply an atomic human review decision with optimistic revision locking and audit log."""
    reviewer_id = resolve_actor_user_id(db, actor)
    service = ReviewService(draft_repo=draft_repo, doc_repo=doc_repo)
    return service.review_draft(
        db,
        draft_id=draft_id,
        reviewer_id=reviewer_id,
        payload=payload,
    )


@router.get(
    "/{draft_id}/export",
    response_model=DraftExportResponse,
    responses={
        403: {"model": ErrorResponse},
        404: {"model": ErrorResponse},
        409: {"model": ErrorResponse},
    },
    summary="Export an approved draft reply for simulated handoff",
)
def export_draft(
    draft_id: UUID,
    _actor: Actor = Depends(get_current_actor),
    db: Session = Depends(get_db),
    draft_repo: DraftRepository = Depends(get_draft_repository),
    doc_repo: DocumentRepository = Depends(get_document_repository),
) -> DraftExportResponse:
    """Return approved reply text only; block unapproved drafts with 409."""
    service = ReviewService(draft_repo=draft_repo, doc_repo=doc_repo)
    return service.export_approved_draft(db, draft_id)
