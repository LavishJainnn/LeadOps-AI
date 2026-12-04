from uuid import UUID

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.models.event import Event


class EventRepository:
    """Data-access queries for inbound Event records."""

    def create(self, db: Session, event: Event) -> Event:
        db.add(event)
        db.flush()
        return event

    def get_by_id(self, db: Session, event_id: UUID) -> Event | None:
        return db.get(Event, event_id)

    def get_by_channel_external_id(
        self, db: Session, channel: str, external_id: str
    ) -> Event | None:
        stmt = select(Event).where(
            Event.channel == channel,
            Event.external_id == external_id,
        )
        return db.scalars(stmt).first()
