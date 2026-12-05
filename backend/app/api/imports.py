from fastapi import APIRouter, Depends, File, UploadFile, status
from sqlalchemy.orm import Session

from app.api.ingest import get_ingestion_service
from app.config import get_settings
from app.db import get_db
from app.dependencies.actor import Actor, get_current_actor
from app.schemas.common import ErrorResponse
from app.schemas.ingest import CsvImportResponse
from app.services.ingestion_service import IngestionService

router = APIRouter(prefix="/imports", tags=["imports"])


@router.post(
    "/csv",
    response_model=CsvImportResponse,
    status_code=status.HTTP_200_OK,
    responses={
        403: {"model": ErrorResponse},
        422: {"model": ErrorResponse},
    },
    summary="Import enquiries row-by-row from a multipart CSV upload",
)
def import_csv_file(
    file: UploadFile = File(...),
    _actor: Actor = Depends(get_current_actor),
    db: Session = Depends(get_db),
    service: IngestionService = Depends(get_ingestion_service),
) -> CsvImportResponse:
    """Validate an uploaded CSV file and normalize/ingest each row via CsvRowAdapter."""
    settings = get_settings()
    raw_bytes = file.file.read(settings.max_csv_bytes + 1)
    return service.import_csv(
        db,
        filename=file.filename or "",
        raw_bytes=raw_bytes,
        content_type=file.content_type,
    )
