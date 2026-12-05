from uuid import UUID

from sqlalchemy import func, select, update
from sqlalchemy.orm import Session

from app.models.chunk import Chunk
from app.models.document import Document
from app.schemas.rag import CitationItem, RetrievedChunk


class DocumentRepository:
    """Data-access queries for knowledge Documents and pgvector Chunks."""

    def create_with_chunks(
        self, db: Session, document: Document, chunks: list[Chunk]
    ) -> Document:
        db.add(document)
        db.flush()
        for chunk in chunks:
            chunk.document_id = document.id
            db.add(chunk)
        db.flush()
        return document

    def get_by_id(self, db: Session, document_id: UUID) -> Document | None:
        return db.get(Document, document_id)

    def get_by_fixture_key(self, db: Session, fixture_key: str) -> Document | None:
        stmt = select(Document).where(Document.fixture_key == fixture_key)
        return db.scalars(stmt).first()

    def get_next_version_for_source(self, db: Session, source: str) -> int:
        stmt = select(func.max(Document.version)).where(Document.source == source)
        current_max = db.scalar(stmt)
        return int(current_max or 0) + 1

    def retire_active_for_source(
        self,
        db: Session,
        source: str,
        *,
        exclude_document_id: UUID | None = None,
    ) -> int:
        stmt = (
            update(Document)
            .where(Document.source == source, Document.state == "active")
            .values(state="retired")
        )
        if exclude_document_id is not None:
            stmt = stmt.where(Document.id != exclude_document_id)
        result = db.execute(stmt)
        db.flush()
        return int(result.rowcount or 0)

    def list_documents(
        self,
        db: Session,
        *,
        limit: int,
        offset: int,
        state: str | None = None,
        source: str | None = None,
    ) -> tuple[list[Document], int]:
        filters = []
        if state is not None:
            filters.append(Document.state == state)
        if source is not None:
            filters.append(Document.source == source)

        count_stmt = select(func.count()).select_from(Document).where(*filters)
        total = db.scalar(count_stmt) or 0

        items_stmt = (
            select(Document)
            .where(*filters)
            .order_by(Document.created_at.desc(), Document.version.desc())
            .limit(limit)
            .offset(offset)
        )
        items = list(db.scalars(items_stmt).all())
        return items, total

    def search_active_chunks(
        self,
        db: Session,
        query_embedding: list[float],
        *,
        top_k: int,
        min_similarity: float,
        source: str | None = None,
    ) -> list[RetrievedChunk]:
        """Run exact cosine similarity search over active document chunks via pgvector."""
        distance_expr = Chunk.embedding.cosine_distance(query_embedding).label("distance")
        stmt = (
            select(Chunk, Document, distance_expr)
            .join(Document, Chunk.document_id == Document.id)
            .where(Document.state == "active")
        )
        if source is not None:
            stmt = stmt.where(Document.source == source)

        stmt = stmt.order_by(distance_expr.asc()).limit(top_k)

        rows = db.execute(stmt).all()
        results: list[RetrievedChunk] = []
        for chunk, document, distance in rows:
            similarity = 1.0 - float(distance)
            if similarity >= min_similarity:
                results.append(
                    RetrievedChunk(
                        chunk_id=chunk.id,
                        document_id=document.id,
                        fixture_key=document.fixture_key,
                        title=document.title,
                        source=document.source,
                        version=document.version,
                        page_number=chunk.page_number,
                        text=chunk.text,
                        similarity=round(similarity, 6),
                    )
                )
        return results

    def get_chunks_with_documents_by_ids(
        self, db: Session, chunk_ids: list[UUID]
    ) -> dict[UUID, CitationItem]:
        """Resolve stored citation chunk IDs (including retired documents for audit history)."""
        if not chunk_ids:
            return {}
        stmt = (
            select(Chunk, Document)
            .join(Document, Chunk.document_id == Document.id)
            .where(Chunk.id.in_(chunk_ids))
        )
        rows = db.execute(stmt).all()
        return {
            chunk.id: CitationItem(
                chunk_id=chunk.id,
                document_id=document.id,
                title=document.title,
                source=document.source,
                version=document.version,
                page_number=chunk.page_number,
                excerpt=chunk.text,
                similarity=None,
            )
            for chunk, document in rows
        }
