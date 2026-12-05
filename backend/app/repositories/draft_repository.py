from uuid import UUID

from sqlalchemy import func, select, update
from sqlalchemy.orm import Session, selectinload

from app.models.draft import Draft
from app.models.review import Review
from app.models.run import Run


class DraftRepository:
    """Data-access queries for generated Drafts and human Review audit records."""

    def create(self, db: Session, draft: Draft) -> Draft:
        db.add(draft)
        db.flush()
        return draft

    def get_by_id(
        self,
        db: Session,
        draft_id: UUID,
        *,
        for_update: bool = False,
    ) -> Draft | None:
        stmt = select(Draft).where(Draft.id == draft_id)
        if for_update:
            stmt = stmt.with_for_update()
        return db.scalars(stmt).first()

    def get_detail_by_id(self, db: Session, draft_id: UUID) -> Draft | None:
        stmt = (
            select(Draft)
            .where(Draft.id == draft_id)
            .options(
                selectinload(Draft.run),
                selectinload(Draft.lead),
                selectinload(Draft.reviews),
            )
        )
        return db.scalars(stmt).first()

    def supersede_pending_for_event(
        self,
        db: Session,
        event_id: UUID,
        *,
        exclude_draft_id: UUID | None = None,
    ) -> int:
        """Supersede older pending drafts for a specific event only (retain approved/rejected)."""
        event_run_ids = select(Run.id).where(Run.event_id == event_id)
        stmt = (
            update(Draft)
            .where(Draft.run_id.in_(event_run_ids), Draft.status == "pending")
            .values(status="superseded")
        )
        if exclude_draft_id is not None:
            stmt = stmt.where(Draft.id != exclude_draft_id)
        result = db.execute(stmt)
        db.flush()
        return int(result.rowcount or 0)

    def list_drafts(
        self,
        db: Session,
        *,
        limit: int,
        offset: int,
        status: str | None = None,
        lead_id: UUID | None = None,
    ) -> tuple[list[Draft], int]:
        filters = []
        if status is not None:
            filters.append(Draft.status == status)
        if lead_id is not None:
            filters.append(Draft.lead_id == lead_id)

        count_stmt = select(func.count()).select_from(Draft).where(*filters)
        total = db.scalar(count_stmt) or 0

        items_stmt = (
            select(Draft)
            .where(*filters)
            .options(
                selectinload(Draft.run),
                selectinload(Draft.lead),
                selectinload(Draft.reviews),
            )
            .order_by(Draft.created_at.desc())
            .limit(limit)
            .offset(offset)
        )
        items = list(db.scalars(items_stmt).all())
        return items, total

    def atomic_apply_review(
        self,
        db: Session,
        *,
        draft_id: UUID,
        expected_revision: int,
        next_status: str,
        next_body: str,
    ) -> int:
        """Atomically transition a pending draft at the expected revision and bump revision."""
        stmt = (
            update(Draft)
            .where(
                Draft.id == draft_id,
                Draft.status == "pending",
                Draft.revision == expected_revision,
            )
            .values(
                status=next_status,
                body=next_body,
                revision=expected_revision + 1,
            )
        )
        result = db.execute(stmt)
        db.flush()
        return int(result.rowcount or 0)

    def create_review(self, db: Session, review: Review) -> Review:
        db.add(review)
        db.flush()
        return review
