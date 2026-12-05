from app.ai.embeddings import EmbeddingService
from app.ai.llm_service import LLMService
from app.repositories.document_repository import DocumentRepository


def get_embedding_service() -> EmbeddingService:
    """Dependency provider for EmbeddingService (overridable in tests)."""
    return EmbeddingService()


def get_rag_llm_service() -> LLMService:
    """Dependency provider for RAG LLMService (overridable in tests)."""
    return LLMService()


def get_document_repository() -> DocumentRepository:
    """Dependency provider for DocumentRepository (overridable in tests)."""
    return DocumentRepository()
