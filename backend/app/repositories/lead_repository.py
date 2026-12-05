from datetime import datetime
from uuid import UUID

from sqlalchemy import func, or_, select
from sqlalchemy.orm import Session, selectinload

from app.models.event import Event
from app.models.lead import Lead


class LeadRepository:
    """Data-access queries for Lead records."""

    def create(self, db: Session, lead: Lead) -> Lead:
        db.add(lead)
        db.flush()
        return lead

    def get_by_id(self, db: Session, lead_id: UUID) -> Lead | None:
        return db.get(Lead, lead_id)

    def get_detail_by_id(self, db: Session, lead_id: UUID) -> Lead | None:
        stmt = (
            select(Lead)
            .where(Lead.id == lead_id)
            .options(selectinload(Lead.events), selectinload(Lead.drafts))
        )
        return db.scalars(stmt).first()

    def get_by_email(self, db: Session, email: str) -> Lead | None:
        stmt = select(Lead).where(Lead.email == email)
        return db.scalars(stmt).first()

    def get_by_phone(self, db: Session, phone: str) -> Lead | None:
        stmt = select(Lead).where(Lead.phone == phone)
        return db.scalars(stmt).first()

    def list_leads(
        self,
        db: Session,
        *,
        limit: int,
        offset: int,
        status: str | None = None,
        channel: str | None = None,
        q: str | None = None,
        date_from: datetime | None = None,
        date_to: datetime | None = None,
    ) -> tuple[list[Lead], int]:
        filters = []
        if status is not None:
            filters.append(Lead.status == status)
        if channel is not None:
            filters.append(Lead.events.any(Event.channel == channel))
        if date_from is not None:
            filters.append(Lead.updated_at >= date_from)
        if date_to is not None:
            filters.append(Lead.updated_at <= date_to)
        if q:
            pattern = f"%{q.strip()}%"
            filters.append(
                or_(
                    Lead.name.ilike(pattern),
                    Lead.email.ilike(pattern),
                    Lead.company.ilike(pattern),
                    Lead.phone.ilike(pattern),
                )
            )

        count_stmt = select(func.count()).select_from(Lead).where(*filters)
        total = db.scalar(count_stmt) or 0

        items_stmt = (
            select(Lead)
            .where(*filters)
            .order_by(Lead.updated_at.desc(), Lead.created_at.desc())
            .limit(limit)
            .offset(offset)
        )
        items = list(db.scalars(items_stmt).all())
        return items, total

    def delete(self, db: Session, lead: Lead) -> None:
        db.delete(lead)
        db.flush()
