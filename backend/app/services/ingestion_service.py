from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.adapters import normalize_channel_payload
from app.exceptions import DomainError
from app.models.event import Event
from app.models.lead import Lead
from app.repositories.event_repository import EventRepository
from app.repositories.lead_repository import LeadRepository
from app.schemas.ingest import NormalizedEvent
from app.schemas.lead import ChannelType


@dataclass(frozen=True)
class IngestionResult:
    """Result of an idempotent channel ingestion operation."""

    event: Event
    duplicate: bool
    missing_contact: bool


class IngestionService:
    """Orchestrates normalization, idempotency, and conservative lead deduplication."""

    MAX_CONFLICT_RETRIES = 3

    def __init__(
        self,
        *,
        event_repo: EventRepository | None = None,
        lead_repo: LeadRepository | None = None,
    ) -> None:
        self.event_repo = event_repo or EventRepository()
        self.lead_repo = lead_repo or LeadRepository()

    def _resolve_or_create_lead(
        self, db: Session, normalized: NormalizedEvent
    ) -> tuple[Lead | None, bool]:
        """Resolve exact normalized email/phone conservatively without fuzzy matching."""
        email_str = str(normalized.email) if normalized.email is not None else None
        phone_str = normalized.phone

        lead_by_email = (
            self.lead_repo.get_by_email(db, email_str) if email_str is not None else None
        )
        lead_by_phone = (
            self.lead_repo.get_by_phone(db, phone_str) if phone_str is not None else None
        )

        if (
            lead_by_email is not None
            and lead_by_phone is not None
            and lead_by_email.id != lead_by_phone.id
        ):
            # Email and phone map to two different leads -> hold unlinked for admin review.
            return None, True

        matched_lead = lead_by_email or lead_by_phone
        if matched_lead is not None:
            self._backfill_missing_fields(matched_lead, normalized, email_str, phone_str)
            if matched_lead.status in ("approved", "rejected"):
                matched_lead.status = "review"
            matched_lead.updated_at = datetime.now(timezone.utc)
            return matched_lead, False

        new_lead = Lead(
            name=normalized.name,
            email=email_str,
            phone=phone_str,
            company=normalized.company,
            status="new",
        )
        self.lead_repo.create(db, new_lead)
        return new_lead, False

    @staticmethod
    def _backfill_missing_fields(
        lead: Lead,
        normalized: NormalizedEvent,
        email_str: str | None,
        phone_str: str | None,
    ) -> None:
        """Populate null fields on a matched lead without overwriting existing values."""
        if lead.name is None and normalized.name is not None:
            lead.name = normalized.name
        if lead.company is None and normalized.company is not None:
            lead.company = normalized.company
        if lead.email is None and email_str is not None:
            lead.email = email_str
        if lead.phone is None and phone_str is not None:
            lead.phone = phone_str

    def ingest(
        self,
        db: Session,
        *,
        channel: ChannelType,
        raw_payload: dict[str, Any],
    ) -> IngestionResult:
        """Normalize raw channel input and persist event/lead idempotently."""
        normalized = normalize_channel_payload(channel, raw_payload)
        payload_hash = normalized.compute_payload_hash()
        missing_contact = normalized.missing_contact

        for _ in range(self.MAX_CONFLICT_RETRIES):
            existing_event = self.event_repo.get_by_channel_external_id(
                db, normalized.channel, normalized.external_id
            )
            if existing_event is not None:
                if existing_event.payload_hash == payload_hash:
                    return IngestionResult(
                        event=existing_event,
                        duplicate=True,
                        missing_contact=missing_contact,
                    )
                raise DomainError(
                    409,
                    "EVENT_PAYLOAD_CONFLICT",
                    "An event with this channel and external_id already exists with a different payload.",
                )

            try:
                lead, identity_conflict = self._resolve_or_create_lead(db, normalized)
                event = Event(
                    lead_id=lead.id if lead is not None else None,
                    channel=normalized.channel,
                    external_id=normalized.external_id,
                    occurred_at=normalized.occurred_at,
                    message=normalized.message,
                    subject=normalized.subject,
                    raw_payload=dict(raw_payload),
                    payload_hash=payload_hash,
                    identity_conflict=identity_conflict,
                )
                self.event_repo.create(db, event)
                db.commit()
            except IntegrityError:
                db.rollback()
                continue

            db.refresh(event)
            return IngestionResult(
                event=event,
                duplicate=False,
                missing_contact=missing_contact,
            )

        raise DomainError(
            409,
            "INGESTION_CONFLICT",
            "Concurrent ingestion conflict detected; please retry.",
        )
