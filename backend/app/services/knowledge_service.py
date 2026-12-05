from sqlalchemy.orm import Session

from app.ai.client import LLMNonRetryableError, LLMTransientError
from app.ai.embeddings import EmbeddingService
from app.ai.llm_service import LLMService
from app.config import Settings, get_settings
from app.exceptions import DomainError
from app.rag.context import ABSTENTION_ANSWER, assemble_context
from app.repositories.document_repository import DocumentRepository
from app.schemas.rag import CitationItem, KnowledgeAskResponse, RetrievedChunk


class KnowledgeService:
    """Orchestrates embedding retrieval, context assembly, and grounded answer generation."""

    def __init__(
        self,
        *,
        doc_repo: DocumentRepository | None = None,
        embedding_service: EmbeddingService | None = None,
        llm_service: LLMService | None = None,
        settings: Settings | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.doc_repo = doc_repo or DocumentRepository()
        self.embedding_service = embedding_service
        self.llm_service = llm_service

    def _get_embedding_service(self) -> EmbeddingService:
        if self.embedding_service is not None:
            return self.embedding_service
        return EmbeddingService(settings=self.settings)

    def _get_llm_service(self) -> LLMService:
        if self.llm_service is not None:
            return self.llm_service
        return LLMService(settings=self.settings)

    def retrieve_relevant_chunks(
        self,
        db: Session,
        *,
        query: str,
        source: str | None = None,
    ) -> list[RetrievedChunk]:
        """Embed a query and retrieve matching active chunks above similarity threshold."""
        embedding_service = self._get_embedding_service()
        try:
            query_vector = embedding_service.embed_query(query)
        except LLMTransientError as exc:
            raise DomainError(503, exc.code, exc.message) from exc
        except LLMNonRetryableError as exc:
            raise DomainError(502, exc.code, exc.message) from exc

        return self.doc_repo.search_active_chunks(
            db,
            query_vector,
            top_k=self.settings.retrieval_k,
            min_similarity=self.settings.similarity_min,
            source=source,
        )

    def ask_question(
        self,
        db: Session,
        *,
        question: str,
        source: str | None = None,
    ) -> KnowledgeAskResponse:
        """Answer a knowledge question strictly from active documents with verified citations."""
        chunks = self.retrieve_relevant_chunks(db, query=question, source=source)
        if not chunks:
            return KnowledgeAskResponse(
                answer=ABSTENTION_ANSWER,
                abstained=True,
                citations=[],
            )

        context_xml, included_chunks = assemble_context(
            chunks,
            max_chars=self.settings.rag_max_context_chars,
        )
        if not included_chunks:
            return KnowledgeAskResponse(
                answer=ABSTENTION_ANSWER,
                abstained=True,
                citations=[],
            )

        chunk_by_id = {str(chunk.chunk_id): chunk for chunk in included_chunks}
        llm_service = self._get_llm_service()
        try:
            result = llm_service.generate_grounded_answer(
                question=question,
                context_xml=context_xml,
                allowed_chunk_ids=set(chunk_by_id.keys()),
            )
        except LLMTransientError as exc:
            raise DomainError(503, exc.code, exc.message) from exc
        except LLMNonRetryableError as exc:
            raise DomainError(502, exc.code, exc.message) from exc

        citations = [
            CitationItem(
                chunk_id=chunk.chunk_id,
                document_id=chunk.document_id,
                title=chunk.title,
                source=chunk.source,
                version=chunk.version,
                page_number=chunk.page_number,
                excerpt=chunk.text,
                similarity=chunk.similarity,
            )
            for chunk_id in result.citation_chunk_ids
            if (chunk := chunk_by_id.get(chunk_id)) is not None
        ]

        return KnowledgeAskResponse(
            answer=result.answer,
            abstained=result.abstained,
            citations=citations,
        )
