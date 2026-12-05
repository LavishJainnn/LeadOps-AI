from fastapi import APIRouter, Depends, status
from sqlalchemy.orm import Session

from app.ai.embeddings import EmbeddingService
from app.ai.llm_service import LLMService
from app.db import get_db
from app.dependencies.actor import Actor, get_current_actor
from app.dependencies.rag import (
    get_document_repository,
    get_embedding_service,
    get_rag_llm_service,
)
from app.repositories.document_repository import DocumentRepository
from app.schemas.common import ErrorResponse
from app.schemas.rag import KnowledgeAskRequest, KnowledgeAskResponse
from app.services.knowledge_service import KnowledgeService

router = APIRouter(prefix="/knowledge", tags=["knowledge"])


@router.post(
    "/ask",
    response_model=KnowledgeAskResponse,
    status_code=status.HTTP_200_OK,
    responses={
        422: {"model": ErrorResponse},
        502: {"model": ErrorResponse},
        503: {"model": ErrorResponse},
    },
    summary="Answer a service question grounded in active knowledge documents",
)
def ask_knowledge(
    payload: KnowledgeAskRequest,
    _actor: Actor = Depends(get_current_actor),
    db: Session = Depends(get_db),
    embedding_service: EmbeddingService = Depends(get_embedding_service),
    llm_service: LLMService = Depends(get_rag_llm_service),
    doc_repo: DocumentRepository = Depends(get_document_repository),
) -> KnowledgeAskResponse:
    """Retrieve active chunks, generate a grounded answer, and verify citations."""
    service = KnowledgeService(
        doc_repo=doc_repo,
        embedding_service=embedding_service,
        llm_service=llm_service,
    )
    return service.ask_question(db, question=payload.question, source=payload.source)
