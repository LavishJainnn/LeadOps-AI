from typing import Any

from fastapi import APIRouter, Depends, Response, status
from fastapi.exceptions import RequestValidationError
from pydantic import ValidationError
from sqlalchemy.orm import Session

from app.db import get_db
from app.dependencies.actor import Actor, get_current_actor
from app.schemas.common import ErrorResponse
from app.schemas.ingest import IngestResponse, WebIngestPayload
from app.schemas.lead import ChannelType
from app.services.ingestion_service import IngestionResult, IngestionService

router = APIRouter(prefix="/ingest", tags=["ingest"])
ingestion_service = IngestionService()


def get_ingestion_service() -> IngestionService:
    """Dependency provider for IngestionService (overridable in tests)."""
    return ingestion_service


def _build_ingest_response(
    result: IngestionResult, response: Response
) -> IngestResponse:
    response.status_code = (
        status.HTTP_200_OK if result.duplicate else status.HTTP_201_CREATED
    )
    return IngestResponse(
        event_id=result.event.id,
        lead_id=result.event.lead_id,
        channel=result.event.channel,  # type: ignore[arg-type]
        external_id=result.event.external_id,
        duplicate=result.duplicate,
        identity_conflict=result.event.identity_conflict,
        missing_contact=result.missing_contact,
        occurred_at=result.event.occurred_at,
    )


def _ingest_with_validation(
    db: Session,
    *,
    service: IngestionService,
    channel: ChannelType,
    raw_payload: dict[str, Any],
    response: Response,
) -> IngestResponse:
    try:
        result = service.ingest(
            db, channel=channel, raw_payload=raw_payload
        )
    except ValidationError as exc:
        raise RequestValidationError(exc.errors()) from exc
    return _build_ingest_response(result, response)


@router.post(
    "/web",
    response_model=IngestResponse,
    status_code=status.HTTP_201_CREATED,
    responses={
        200: {"model": IngestResponse, "description": "Idempotent duplicate replay"},
        409: {"model": ErrorResponse},
        422: {"model": ErrorResponse},
    },
    summary="Ingest a web-form lead submission",
)
def ingest_web_form(
    payload: WebIngestPayload,
    response: Response,
    _actor: Actor = Depends(get_current_actor),
    db: Session = Depends(get_db),
    service: IngestionService = Depends(get_ingestion_service),
) -> IngestResponse:
    """Normalize, validate, deduplicate, and store an inbound web-form enquiry."""
    raw_payload = payload.model_dump(exclude_unset=True)
    return _ingest_with_validation(
        db, service=service, channel="web", raw_payload=raw_payload, response=response
    )


@router.post(
    "/{channel}",
    response_model=IngestResponse,
    status_code=status.HTTP_201_CREATED,
    responses={
        200: {"model": IngestResponse, "description": "Idempotent duplicate replay"},
        409: {"model": ErrorResponse},
        422: {"model": ErrorResponse},
    },
    summary="Ingest a raw channel enquiry",
)
def ingest_channel_event(
    channel: ChannelType,
    raw_payload: dict[str, Any],
    response: Response,
    _actor: Actor = Depends(get_current_actor),
    db: Session = Depends(get_db),
    service: IngestionService = Depends(get_ingestion_service),
) -> IngestResponse:
    """Normalize, validate, deduplicate, and store an inbound enquiry from any channel."""
    return _ingest_with_validation(
        db, service=service, channel=channel, raw_payload=raw_payload, response=response
    )
