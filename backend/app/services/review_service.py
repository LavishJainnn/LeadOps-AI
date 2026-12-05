from datetime import datetime, timezone
import logging
from uuid import UUID

from sqlalchemy.orm import Session

from app.exceptions import DomainError
from app.models.draft import Draft
from app.models.review import Review
from app.repositories.document_repository import DocumentRepository
from app.repositories.draft_repository import DraftRepository
from app.repositories.lead_repository import LeadRepository
from app.schemas.draft import (
    DraftExportResponse,
    DraftResponse,
    DraftReviewRequest,
    ReviewResponse,
)
from app.schemas.extraction import StoredLeadExtraction
from app.schemas.rag import CitationItem

logger = logging.getLogger("leadops.review")


class ReviewService:
    """Business logic for review queue inspection, atomic draft reviews, and approved export."""

    def __init__(
        self,
        *,
        draft_repo: DraftRepository | None = None,
        lead_repo: LeadRepository | None = None,
        doc_repo: DocumentRepository | None = None,
    ) -> None:
        self.draft_repo = draft_repo or DraftRepository()
        self.lead_repo = lead_repo or LeadRepository()
        self.doc_repo = doc_repo or DocumentRepository()

    @staticmethod
    def _parse_chunk_uuids(raw_ids: list[str]) -> list[UUID]:
        parsed: list[UUID] = []
        for raw_id in raw_ids:
            try:
                parsed.append(UUID(str(raw_id)))
            except ValueError:
                continue
        return parsed

    def _resolve_citations_for_drafts(
        self, db: Session, drafts: list[Draft]
    ) -> dict[UUID, CitationItem]:
        all_chunk_ids: list[UUID] = []
        seen: set[UUID] = set()
        for draft in drafts:
            for cid in self._parse_chunk_uuids(draft.citation_chunk_ids or []):
                if cid not in seen:
                    seen.add(cid)
                    all_chunk_ids.append(cid)
        return self.doc_repo.get_chunks_with_documents_by_ids(db, all_chunk_ids)

    def to_draft_response(
        self,
        draft: Draft,
        *,
        citation_map: dict[UUID, CitationItem],
    ) -> DraftResponse:
        """Serialize a Draft with run extraction, lead metadata, hydrated citations, and reviews."""
        citations: list[CitationItem] = []
        for cid in self._parse_chunk_uuids(draft.citation_chunk_ids or []):
            citation = citation_map.get(cid)
            if citation is not None:
                citations.append(citation)

        extraction = (
            StoredLeadExtraction.model_validate(draft.run.extraction)
            if draft.run is not None and draft.run.extraction is not None
            else None
        )
        ordered_reviews = sorted(draft.reviews or [], key=lambda r: r.created_at)

        return DraftResponse(
            id=draft.id,
            run_id=draft.run_id,
            event_id=draft.run.event_id,
            lead_id=draft.lead_id,
            body=draft.body,
            citation_chunk_ids=list(draft.citation_chunk_ids or []),
            citations=citations,
            status=draft.status,  # type: ignore[arg-type]
            revision=draft.revision,
            created_at=draft.created_at,
            lead_name=draft.lead.name if draft.lead is not None else None,
            lead_email=draft.lead.email if draft.lead is not None else None,
            lead_phone=draft.lead.phone if draft.lead is not None else None,
            lead_status=draft.lead.status if draft.lead is not None else None,  # type: ignore[arg-type]
            extraction=extraction,
            reviews=[ReviewResponse.model_validate(rev) for rev in ordered_reviews],
        )

    def list_drafts(
        self,
        db: Session,
        *,
        limit: int,
        offset: int,
        status: str | None = None,
        lead_id: UUID | None = None,
    ) -> tuple[list[DraftResponse], int]:
        drafts, total = self.draft_repo.list_drafts(
            db,
            limit=limit,
            offset=offset,
            status=status,
            lead_id=lead_id,
        )
        citation_map = self._resolve_citations_for_drafts(db, drafts)
        responses = [
            self.to_draft_response(draft, citation_map=citation_map)
            for draft in drafts
        ]
        return responses, total

    def get_draft_detail(self, db: Session, draft_id: UUID) -> DraftResponse:
        draft = self.draft_repo.get_detail_by_id(db, draft_id)
        if draft is None:
            raise DomainError(404, "DRAFT_NOT_FOUND", "Draft not found.")
        citation_map = self._resolve_citations_for_drafts(db, [draft])
        return self.to_draft_response(draft, citation_map=citation_map)

    def review_draft(
        self,
        db: Session,
        *,
        draft_id: UUID,
        reviewer_id: UUID,
        payload: DraftReviewRequest,
    ) -> DraftResponse:
        """Atomically apply approve, edit_approve, or reject with revision check and audit log."""
        draft = self.draft_repo.get_by_id(db, draft_id, for_update=True)
        if draft is None:
            raise DomainError(404, "DRAFT_NOT_FOUND", "Draft not found.")

        if draft.status != "pending":
            raise DomainError(
                409,
                "INVALID_DRAFT_STATE",
                f"Cannot review draft in '{draft.status}' state.",
            )

        if draft.revision != payload.revision:
            raise DomainError(
                409,
                "STALE_DRAFT_REVISION",
                "Draft revision is stale; reload the latest draft before reviewing.",
            )

        original_body = draft.body
        if payload.decision == "approve":
            next_status = "approved"
            next_body = original_body
            final_body: str | None = original_body
        elif payload.decision == "edit_approve":
            next_status = "approved"
            next_body = payload.edited_body or ""
            final_body = next_body
        else:
            next_status = "rejected"
            next_body = original_body
            final_body = None

        updated_rows = self.draft_repo.atomic_apply_review(
            db,
            draft_id=draft.id,
            expected_revision=payload.revision,
            next_status=next_status,
            next_body=next_body,
        )
        if updated_rows != 1:
            db.rollback()
            raise DomainError(
                409,
                "STALE_DRAFT_REVISION",
                "Concurrent review or stale revision detected; reload and retry.",
            )

        review = Review(
            draft_id=draft.id,
            reviewer_id=reviewer_id,
            decision=payload.decision,
            original_body=original_body,
            final_body=final_body,
            reason=payload.reason,
        )
        self.draft_repo.create_review(db, review)

        lead = self.lead_repo.get_by_id(db, draft.lead_id)
        if lead is not None:
            lead.status = "approved" if next_status == "approved" else "rejected"
            lead.updated_at = datetime.now(timezone.utc)

        db.commit()
        db.refresh(draft)

        logger.info(
            "Draft reviewed draft_id=%s review_id=%s decision=%s reviewer_id=%s new_status=%s",
            draft.id,
            review.id,
            payload.decision,
            reviewer_id,
            next_status,
        )

        refreshed = self.draft_repo.get_detail_by_id(db, draft.id)
        if refreshed is None:
            raise DomainError(404, "DRAFT_NOT_FOUND", "Draft not found after review.")
        citation_map = self._resolve_citations_for_drafts(db, [refreshed])
        return self.to_draft_response(refreshed, citation_map=citation_map)

    def export_approved_draft(self, db: Session, draft_id: UUID) -> DraftExportResponse:
        """Return approved reply text for simulated handoff; block unapproved drafts."""
        draft = self.draft_repo.get_by_id(db, draft_id)
        if draft is None:
            raise DomainError(404, "DRAFT_NOT_FOUND", "Draft not found.")

        if draft.status != "approved":
            raise DomainError(
                409,
                "DRAFT_NOT_APPROVED",
                f"Only approved drafts can be exported (current state: '{draft.status}').",
            )

        return DraftExportResponse(
            draft_id=draft.id,
            lead_id=draft.lead_id,
            status="approved",
            body=draft.body,
            citation_chunk_ids=list(draft.citation_chunk_ids or []),
            handoff_mode="simulated",
        )
