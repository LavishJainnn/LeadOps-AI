from datetime import datetime, timezone
from uuid import UUID

from sqlalchemy import select, update
from sqlalchemy.orm import Session

from app.models.event import Event
from app.models.run import Run


class RunRepository:
    """Data-access queries for AI extraction Run records."""

    def create(self, db: Session, run: Run) -> Run:
        db.add(run)
        db.flush()
        return run

    def get_by_id(self, db: Session, run_id: UUID) -> Run | None:
        return db.get(Run, run_id)

    def get_running_for_event(self, db: Session, event_id: UUID) -> Run | None:
        stmt = select(Run).where(Run.event_id == event_id, Run.state == "running")
        return db.scalars(stmt).first()

    def get_latest_for_lead(self, db: Session, lead_id: UUID) -> Run | None:
        stmt = (
            select(Run)
            .join(Event, Run.event_id == Event.id)
            .where(Event.lead_id == lead_id)
            .order_by(Run.created_at.desc())
            .limit(1)
        )
        return db.scalars(stmt).first()

    def get_latest_succeeded_for_lead(self, db: Session, lead_id: UUID) -> Run | None:
        stmt = (
            select(Run)
            .join(Event, Run.event_id == Event.id)
            .where(Event.lead_id == lead_id, Run.state == "succeeded")
            .order_by(Run.created_at.desc())
            .limit(1)
        )
        return db.scalars(stmt).first()

    def mark_stale_running_failed(
        self,
        db: Session,
        *,
        older_than: datetime,
        error_code: str = "RUN_TIMEOUT_STALE",
    ) -> int:
        now = datetime.now(timezone.utc)
        stmt = (
            update(Run)
            .where(Run.state == "running", Run.created_at < older_than)
            .values(state="failed", error_code=error_code, finished_at=now)
        )
        result = db.execute(stmt)
        db.flush()
        return int(result.rowcount or 0)
