from uuid import UUID

from fastapi import APIRouter, Depends, File, Form, Query, UploadFile, status
from sqlalchemy.orm import Session

from app.ai.embeddings import EmbeddingService
from app.config import get_settings
from app.db import get_db
from app.dependencies.actor import (
    Actor,
    get_current_actor,
    require_admin,
    resolve_actor_user_id,
)
from app.dependencies.rag import get_document_repository, get_embedding_service
from app.repositories.document_repository import DocumentRepository
from app.schemas.common import ErrorResponse
from app.schemas.rag import DocumentListResponse, DocumentResponse, DocumentState
from app.services.document_service import DocumentService

router = APIRouter(prefix="/documents", tags=["documents"])


@router.post(
    "",
    response_model=DocumentResponse,
    status_code=status.HTTP_201_CREATED,
    responses={
        403: {"model": ErrorResponse},
        409: {"model": ErrorResponse},
        422: {"model": ErrorResponse},
        502: {"model": ErrorResponse},
        503: {"model": ErrorResponse},
    },
    summary="Upload and embed a knowledge document as pending",
)
def upload_document(
    file: UploadFile = File(...),
    title: str = Form(...),
    source: str = Form(...),
    actor: Actor = Depends(require_admin),
    db: Session = Depends(get_db),
    embedding_service: EmbeddingService = Depends(get_embedding_service),
    doc_repo: DocumentRepository = Depends(get_document_repository),
) -> DocumentResponse:
    """Load PDF/TXT/MD, chunk text, generate embeddings, and store as pending."""
    settings = get_settings()
    raw_bytes = file.file.read(settings.max_document_bytes + 1)
    actor_user_id = resolve_actor_user_id(db, actor)

    service = DocumentService(
        doc_repo=doc_repo,
        embedding_service=embedding_service,
        settings=settings,
    )
    document = service.upload_document(
        db,
        filename=file.filename or "",
        raw_bytes=raw_bytes,
        content_type=file.content_type,
        title=title,
        source=source,
        created_by=actor_user_id,
    )
    return DocumentResponse.model_validate(document)


@router.get(
    "",
    response_model=DocumentListResponse,
    summary="List knowledge documents and lifecycle states",
)
def list_documents(
    limit: int = Query(default=20, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
    state: DocumentState | None = Query(default=None),
    source: str | None = Query(default=None, max_length=255),
    _actor: Actor = Depends(get_current_actor),
    db: Session = Depends(get_db),
    doc_repo: DocumentRepository = Depends(get_document_repository),
) -> DocumentListResponse:
    """Return paginated knowledge documents filtered by state or source."""
    service = DocumentService(doc_repo=doc_repo)
    items, total = service.list_documents(
        db,
        limit=limit,
        offset=offset,
        state=state,
        source=source,
    )
    return DocumentListResponse(
        items=[DocumentResponse.model_validate(item) for item in items],
        total=total,
        limit=limit,
        offset=offset,
    )


@router.post(
    "/{document_id}/activate",
    response_model=DocumentResponse,
    responses={
        403: {"model": ErrorResponse},
        404: {"model": ErrorResponse},
        409: {"model": ErrorResponse},
    },
    summary="Activate a pending document version and retire prior active versions",
)
def activate_document(
    document_id: UUID,
    _actor: Actor = Depends(require_admin),
    db: Session = Depends(get_db),
    doc_repo: DocumentRepository = Depends(get_document_repository),
) -> DocumentResponse:
    """Admin-only activation making the document searchable in RAG retrieval."""
    service = DocumentService(doc_repo=doc_repo)
    document = service.activate_document(db, document_id)
    return DocumentResponse.model_validate(document)


@router.post(
    "/{document_id}/retire",
    response_model=DocumentResponse,
    responses={
        403: {"model": ErrorResponse},
        404: {"model": ErrorResponse},
        409: {"model": ErrorResponse},
    },
    summary="Retire a knowledge document version",
)
def retire_document(
    document_id: UUID,
    _actor: Actor = Depends(require_admin),
    db: Session = Depends(get_db),
    doc_repo: DocumentRepository = Depends(get_document_repository),
) -> DocumentResponse:
    """Admin-only retirement removing the document from retrieval while keeping history."""
    service = DocumentService(doc_repo=doc_repo)
    document = service.retire_document(db, document_id)
    return DocumentResponse.model_validate(document)
