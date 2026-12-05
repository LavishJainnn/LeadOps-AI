from app.ai.embeddings import EmbeddingService
from app.ai.llm_service import LLMService
from app.repositories.document_repository import DocumentRepository
from app.repositories.draft_repository import DraftRepository


def get_embedding_service() -> EmbeddingService:
    """Dependency provider for EmbeddingService (overridable in tests)."""
    return EmbeddingService()


def get_rag_llm_service() -> LLMService:
    """Dependency provider for RAG LLMService (overridable in tests)."""
    return LLMService()


def get_document_repository() -> DocumentRepository:
    """Dependency provider for DocumentRepository (overridable in tests)."""
    return DocumentRepository()


def get_draft_repository() -> DraftRepository:
    """Dependency provider for DraftRepository (overridable in tests)."""
    return DraftRepository()
