from uuid import UUID

from sqlalchemy import func, select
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

    def list_events(
        self,
        db: Session,
        *,
        limit: int,
        offset: int,
        identity_conflict: bool | None = None,
    ) -> tuple[list[Event], int]:
        filters = []
        if identity_conflict is not None:
            filters.append(Event.identity_conflict.is_(identity_conflict))

        count_stmt = select(func.count()).select_from(Event).where(*filters)
        total = db.scalar(count_stmt) or 0

        items_stmt = (
            select(Event)
            .where(*filters)
            .order_by(Event.occurred_at.desc(), Event.created_at.desc())
            .limit(limit)
            .offset(offset)
        )
        items = list(db.scalars(items_stmt).all())
        return items, total
