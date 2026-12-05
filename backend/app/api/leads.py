from datetime import datetime
from uuid import UUID

from fastapi import APIRouter, Depends, Query, Response, status
from sqlalchemy.orm import Session

from app.db import get_db
from app.dependencies.actor import Actor, get_current_actor
from app.repositories.run_repository import RunRepository
from app.schemas.common import ErrorResponse
from app.schemas.extraction import RunResponse, StoredLeadExtraction
from app.schemas.lead import (
    ChannelType,
    LeadCreate,
    LeadDetailResponse,
    LeadListResponse,
    LeadResponse,
    LeadStatus,
    LeadUpdate,
)
from app.services.lead_service import LeadService

router = APIRouter(prefix="/leads", tags=["leads"])
lead_service = LeadService()
run_repository = RunRepository()


@router.post(
    "",
    response_model=LeadResponse,
    status_code=status.HTTP_201_CREATED,
    responses={409: {"model": ErrorResponse}, 422: {"model": ErrorResponse}},
    summary="Create a lead",
)
def create_lead(
    payload: LeadCreate,
    _actor: Actor = Depends(get_current_actor),
    db: Session = Depends(get_db),
) -> LeadResponse:
    """Create a new lead record with conservative email/phone uniqueness checks."""
    lead = lead_service.create_lead(db, payload)
    return LeadResponse.model_validate(lead)


@router.get(
    "",
    response_model=LeadListResponse,
    summary="List leads",
)
def list_leads(
    limit: int = Query(default=20, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
    lead_status: LeadStatus | None = Query(default=None, alias="status"),
    channel: ChannelType | None = Query(default=None),
    q: str | None = Query(default=None, max_length=200),
    date_from: datetime | None = Query(default=None),
    date_to: datetime | None = Query(default=None),
    _actor: Actor = Depends(get_current_actor),
    db: Session = Depends(get_db),
) -> LeadListResponse:
    """Return paginated lead summaries with optional status, channel, date, and text filters."""
    items, total = lead_service.list_leads(
        db,
        limit=limit,
        offset=offset,
        status=lead_status,
        channel=channel,
        q=q,
        date_from=date_from,
        date_to=date_to,
    )
    return LeadListResponse(
        items=[LeadResponse.model_validate(item) for item in items],
        total=total,
        limit=limit,
        offset=offset,
    )


@router.get(
    "/{lead_id}",
    response_model=LeadDetailResponse,
    responses={404: {"model": ErrorResponse}},
    summary="Get lead detail",
)
def get_lead(
    lead_id: UUID,
    _actor: Actor = Depends(get_current_actor),
    db: Session = Depends(get_db),
) -> LeadDetailResponse:
    """Return a single lead along with linked events, drafts, and latest run state."""
    lead = lead_service.get_lead_detail(db, lead_id)
    events = sorted(lead.events, key=lambda e: e.occurred_at, reverse=True)
    drafts = sorted(lead.drafts, key=lambda d: d.created_at, reverse=True)
    latest_succeeded_run = run_repository.get_latest_succeeded_for_lead(db, lead.id)
    latest_run = run_repository.get_latest_for_lead(db, lead.id)
    latest_extraction = (
        StoredLeadExtraction.model_validate(latest_succeeded_run.extraction)
        if latest_succeeded_run is not None and latest_succeeded_run.extraction is not None
        else None
    )
    return LeadDetailResponse(
        id=lead.id,
        name=lead.name,
        email=lead.email,
        phone=lead.phone,
        company=lead.company,
        status=lead.status,  # type: ignore[arg-type]
        created_at=lead.created_at,
        updated_at=lead.updated_at,
        events=events,  # type: ignore[arg-type]
        latest_drafts=drafts,  # type: ignore[arg-type]
        latest_qualification=latest_extraction.qualification if latest_extraction else None,
        latest_extraction=latest_extraction,
        latest_run=RunResponse.model_validate(latest_run) if latest_run is not None else None,
    )


@router.patch(
    "/{lead_id}",
    response_model=LeadResponse,
    responses={
        404: {"model": ErrorResponse},
        409: {"model": ErrorResponse},
        422: {"model": ErrorResponse},
    },
    summary="Update a lead",
)
def update_lead(
    lead_id: UUID,
    payload: LeadUpdate,
    _actor: Actor = Depends(get_current_actor),
    db: Session = Depends(get_db),
) -> LeadResponse:
    """Partially update lead contact fields or review status."""
    lead = lead_service.update_lead(db, lead_id, payload)
    return LeadResponse.model_validate(lead)


@router.delete(
    "/{lead_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    responses={404: {"model": ErrorResponse}},
    summary="Delete a lead",
)
def delete_lead(
    lead_id: UUID,
    _actor: Actor = Depends(get_current_actor),
    db: Session = Depends(get_db),
) -> Response:
    """Delete an existing lead by ID."""
    lead_service.delete_lead(db, lead_id)
    return Response(status_code=status.HTTP_204_NO_CONTENT)
