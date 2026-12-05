from datetime import datetime, timezone
from uuid import UUID

from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.exceptions import DomainError
from app.models.lead import Lead
from app.repositories.lead_repository import LeadRepository
from app.schemas.lead import LeadCreate, LeadUpdate


class LeadService:
    """Business logic and transactional boundaries for Lead CRUD operations."""

    def __init__(self, repo: LeadRepository | None = None) -> None:
        self.repo = repo or LeadRepository()

    def _ensure_unique_contacts(
        self,
        db: Session,
        *,
        email: str | None,
        phone: str | None,
        exclude_lead_id: UUID | None = None,
    ) -> None:
        if email is not None:
            existing_email = self.repo.get_by_email(db, email)
            if existing_email is not None and existing_email.id != exclude_lead_id:
                raise DomainError(
                    409,
                    "LEAD_EMAIL_CONFLICT",
                    "A lead with this email address already exists.",
                )

        if phone is not None:
            existing_phone = self.repo.get_by_phone(db, phone)
            if existing_phone is not None and existing_phone.id != exclude_lead_id:
                raise DomainError(
                    409,
                    "LEAD_PHONE_CONFLICT",
                    "A lead with this phone number already exists.",
                )

    def create_lead(self, db: Session, payload: LeadCreate) -> Lead:
        self._ensure_unique_contacts(db, email=payload.email, phone=payload.phone)
        lead = Lead(
            name=payload.name,
            email=payload.email,
            phone=payload.phone,
            company=payload.company,
            status=payload.status,
        )
        try:
            self.repo.create(db, lead)
            db.commit()
        except IntegrityError as exc:
            db.rollback()
            raise DomainError(
                409,
                "LEAD_CONFLICT",
                "Lead violates a uniqueness constraint.",
            ) from exc
        db.refresh(lead)
        return lead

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
        return self.repo.list_leads(
            db,
            limit=limit,
            offset=offset,
            status=status,
            channel=channel,
            q=q,
            date_from=date_from,
            date_to=date_to,
        )

    def get_lead_detail(self, db: Session, lead_id: UUID) -> Lead:
        lead = self.repo.get_detail_by_id(db, lead_id)
        if lead is None:
            raise DomainError(404, "LEAD_NOT_FOUND", "Lead not found.")
        return lead

    def update_lead(self, db: Session, lead_id: UUID, payload: LeadUpdate) -> Lead:
        lead = self.repo.get_by_id(db, lead_id)
        if lead is None:
            raise DomainError(404, "LEAD_NOT_FOUND", "Lead not found.")

        updates = payload.model_dump(exclude_unset=True)
        if "status" in updates and updates["status"] is None:
            raise DomainError(422, "INVALID_STATUS", "Lead status cannot be null.")

        next_email = updates["email"] if "email" in updates else lead.email
        next_phone = updates["phone"] if "phone" in updates else lead.phone
        self._ensure_unique_contacts(
            db,
            email=next_email,
            phone=next_phone,
            exclude_lead_id=lead.id,
        )

        for field, value in updates.items():
            setattr(lead, field, value)
        lead.updated_at = datetime.now(timezone.utc)

        try:
            db.commit()
        except IntegrityError as exc:
            db.rollback()
            raise DomainError(
                409,
                "LEAD_CONFLICT",
                "Lead violates a uniqueness constraint.",
            ) from exc
        db.refresh(lead)
        return lead

    def delete_lead(self, db: Session, lead_id: UUID) -> None:
        lead = self.repo.get_by_id(db, lead_id)
        if lead is None:
            raise DomainError(404, "LEAD_NOT_FOUND", "Lead not found.")
        self.repo.delete(db, lead)
        db.commit()
