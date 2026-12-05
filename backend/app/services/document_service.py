from uuid import UUID

from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.ai.client import LLMNonRetryableError, LLMTransientError
from app.ai.embeddings import EmbeddingService
from app.config import Settings, get_settings
from app.exceptions import DomainError
from app.models.chunk import Chunk
from app.models.document import Document
from app.normalization import clean_required_str
from app.rag.chunker import chunk_fixture_text, chunk_pages
from app.rag.loader import compute_content_hash, load_document_bytes, normalize_document_text
from app.repositories.document_repository import DocumentRepository
from app.schemas.rag import DocumentFixtureCreate


class DocumentService:
    """Business logic and transactional boundaries for knowledge documents and embeddings."""

    def __init__(
        self,
        *,
        doc_repo: DocumentRepository | None = None,
        embedding_service: EmbeddingService | None = None,
        settings: Settings | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.doc_repo = doc_repo or DocumentRepository()
        self.embedding_service = embedding_service

    def _get_embedding_service(self) -> EmbeddingService:
        if self.embedding_service is not None:
            return self.embedding_service
        return EmbeddingService(settings=self.settings)

    def _embed_chunk_texts(
        self, texts: list[str], *, title: str
    ) -> list[list[float]]:
        embedding_service = self._get_embedding_service()
        try:
            return embedding_service.embed_documents(texts, title=title)
        except LLMTransientError as exc:
            raise DomainError(503, exc.code, exc.message) from exc
        except LLMNonRetryableError as exc:
            raise DomainError(502, exc.code, exc.message) from exc

    def upload_document(
        self,
        db: Session,
        *,
        filename: str,
        raw_bytes: bytes,
        content_type: str | None,
        title: str,
        source: str,
        created_by: UUID,
    ) -> Document:
        """Load, chunk, embed (outside DB tx), and store a pending document with chunks."""
        clean_title = clean_required_str(title)
        clean_source = clean_required_str(source)
        if not clean_title:
            raise DomainError(422, "INVALID_TITLE", "Document title is required.")
        if not clean_source:
            raise DomainError(422, "INVALID_SOURCE", "Document source is required.")
        if len(clean_title) > 255 or len(clean_source) > 255:
            raise DomainError(
                422,
                "INVALID_METADATA",
                "Document title and source must be at most 255 characters.",
            )

        loaded = load_document_bytes(
            filename=filename,
            raw_bytes=raw_bytes,
            content_type=content_type,
            max_bytes=self.settings.max_document_bytes,
        )
        text_chunks = chunk_pages(
            loaded.pages,
            target_tokens=self.settings.chunk_target_tokens,
            overlap_tokens=self.settings.chunk_overlap_tokens,
        )
        if not text_chunks:
            raise DomainError(422, "EMPTY_DOCUMENT", "Document produced no indexable chunks.")

        # External embedding API calls occur strictly outside any DB write transaction.
        vectors = self._embed_chunk_texts(
            [chunk.text for chunk in text_chunks],
            title=clean_title,
        )

        version = self.doc_repo.get_next_version_for_source(db, clean_source)
        document = Document(
            title=clean_title,
            source=clean_source,
            version=version,
            content_hash=loaded.content_hash,
            state="pending",
            created_by=created_by,
        )
        chunk_models = [
            Chunk(
                ordinal=chunk.ordinal,
                text=chunk.text,
                embedding=vector,
                page_number=chunk.page_number,
                token_count=chunk.token_count,
            )
            for chunk, vector in zip(text_chunks, vectors, strict=True)
        ]

        try:
            self.doc_repo.create_with_chunks(db, document, chunk_models)
            db.commit()
        except IntegrityError as exc:
            db.rollback()
            raise DomainError(
                409,
                "DOCUMENT_CONFLICT",
                "Document version conflict; please retry upload.",
            ) from exc

        db.refresh(document)
        return document

    def ingest_fixture_document(
        self,
        db: Session,
        *,
        payload: DocumentFixtureCreate,
        created_by: UUID,
    ) -> Document:
        """Index a short synthetic fixture document as one chunk."""
        if payload.fixture_key:
            existing = self.doc_repo.get_by_fixture_key(db, payload.fixture_key)
            if existing is not None:
                return existing

        normalized = normalize_document_text(payload.content)
        chunks = chunk_fixture_text(normalized)
        if not chunks:
            raise DomainError(422, "EMPTY_DOCUMENT", "Fixture document content is empty.")

        vectors = self._embed_chunk_texts([chunks[0].text], title=payload.title)
        version = (
            payload.version
            if payload.version is not None
            else self.doc_repo.get_next_version_for_source(db, payload.source)
        )
        document = Document(
            fixture_key=payload.fixture_key,
            title=payload.title,
            source=payload.source,
            version=version,
            content_hash=compute_content_hash(normalized),
            state=payload.state,
            created_by=created_by,
        )
        chunk_models = [
            Chunk(
                ordinal=chunks[0].ordinal,
                text=chunks[0].text,
                embedding=vectors[0],
                page_number=chunks[0].page_number,
                token_count=chunks[0].token_count,
            )
        ]
        try:
            self.doc_repo.create_with_chunks(db, document, chunk_models)
            db.commit()
        except IntegrityError as exc:
            db.rollback()
            raise DomainError(
                409,
                "DOCUMENT_CONFLICT",
                "Document fixture or version conflict.",
            ) from exc

        db.refresh(document)
        return document

    def list_documents(
        self,
        db: Session,
        *,
        limit: int,
        offset: int,
        state: str | None = None,
        source: str | None = None,
    ) -> tuple[list[Document], int]:
        return self.doc_repo.list_documents(
            db,
            limit=limit,
            offset=offset,
            state=state,
            source=source,
        )

    def activate_document(self, db: Session, document_id: UUID) -> Document:
        """Activate a pending document version and atomically retire prior active versions."""
        document = self.doc_repo.get_by_id(db, document_id)
        if document is None:
            raise DomainError(404, "DOCUMENT_NOT_FOUND", "Document not found.")

        if document.state != "pending":
            raise DomainError(
                409,
                "INVALID_DOCUMENT_STATE",
                f"Cannot activate document in '{document.state}' state.",
            )

        self.doc_repo.retire_active_for_source(
            db,
            document.source,
            exclude_document_id=document.id,
        )
        document.state = "active"
        db.commit()
        db.refresh(document)
        return document

    def retire_document(self, db: Session, document_id: UUID) -> Document:
        """Retire a pending or active document while retaining it for historical citations."""
        document = self.doc_repo.get_by_id(db, document_id)
        if document is None:
            raise DomainError(404, "DOCUMENT_NOT_FOUND", "Document not found.")

        if document.state == "retired":
            raise DomainError(
                409,
                "INVALID_DOCUMENT_STATE",
                "Document is already retired.",
            )

        document.state = "retired"
        db.commit()
        db.refresh(document)
        return document
