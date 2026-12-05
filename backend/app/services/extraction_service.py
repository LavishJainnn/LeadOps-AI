from datetime import datetime, timezone
from uuid import UUID

from sqlalchemy.exc import IntegrityError, SQLAlchemyError
from sqlalchemy.orm import Session

from app.ai.client import LLMNonRetryableError, LLMTransientError
from app.ai.llm_service import LLMService
from app.ai.prompts import EXTRACTION_PROMPT_VERSION
from app.ai.qualification import compute_qualification
from app.config import Settings, get_settings
from app.exceptions import DomainError
from app.models.run import Run
from app.repositories.event_repository import EventRepository
from app.repositories.lead_repository import LeadRepository
from app.repositories.run_repository import RunRepository
from app.schemas.extraction import StoredLeadExtraction


class ExtractionService:
    """Orchestrates short-transaction Run persistence around external LLM extraction."""

    def __init__(
        self,
        *,
        event_repo: EventRepository | None = None,
        lead_repo: LeadRepository | None = None,
        run_repo: RunRepository | None = None,
        llm_service: LLMService | None = None,
        settings: Settings | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.event_repo = event_repo or EventRepository()
        self.lead_repo = lead_repo or LeadRepository()
        self.run_repo = run_repo or RunRepository()
        self.llm_service = llm_service

    def _get_llm_service(self) -> LLMService:
        if self.llm_service is not None:
            return self.llm_service
        return LLMService(settings=self.settings)

    def _reconcile_running_run_failed(self, db: Session, run_id: UUID) -> None:
        """Best-effort reconciliation to avoid leaving a run stuck in 'running' after a DB failure."""
        try:
            run = self.run_repo.get_by_id(db, run_id)
            if run is not None and run.state == "running":
                run.state = "failed"
                run.error_code = "DB_WRITE_FAILED"
                run.finished_at = datetime.now(timezone.utc)
                db.commit()
        except SQLAlchemyError:
            db.rollback()

    def extract_event(self, db: Session, event_id: UUID) -> Run:
        """Run structured LLM extraction for an inbound event without holding DB locks over I/O."""
        # --- Transaction 1: Validate preconditions and create run=running ---
        event = self.event_repo.get_by_id(db, event_id)
        if event is None:
            raise DomainError(404, "EVENT_NOT_FOUND", "Event not found.")

        if event.identity_conflict or event.lead_id is None:
            raise DomainError(
                409,
                "IDENTITY_CONFLICT",
                "Event has an unresolved identity conflict; resolve before processing.",
            )

        lead = self.lead_repo.get_by_id(db, event.lead_id)
        if lead is None:
            raise DomainError(
                409,
                "IDENTITY_CONFLICT",
                "Event is not linked to a valid lead.",
            )

        existing_running = self.run_repo.get_running_for_event(db, event.id)
        if existing_running is not None:
            raise DomainError(
                409,
                "RUN_ALREADY_RUNNING",
                "An extraction run is already in progress for this event.",
            )

        llm_service = self._get_llm_service()
        prompt_version = (
            self.settings.extraction_prompt_version or EXTRACTION_PROMPT_VERSION
        )
        run = Run(
            event_id=event.id,
            state="running",
            model=llm_service.client.model,
            prompt_version=prompt_version,
        )
        try:
            self.run_repo.create(db, run)
            db.commit()
        except IntegrityError as exc:
            db.rollback()
            raise DomainError(
                409,
                "RUN_ALREADY_RUNNING",
                "An extraction run is already in progress for this event.",
            ) from exc

        run_id = run.id
        event_message = event.message
        has_valid_contact = lead.email is not None or lead.phone is not None

        # --- External LLM call: executed completely outside any DB write transaction ---
        try:
            result = llm_service.extract_lead_requirements(event_message)
        except LLMTransientError as exc:
            self._persist_failed_run(db, run_id, error_code=exc.code)
            raise DomainError(503, exc.code, exc.message) from exc
        except LLMNonRetryableError as exc:
            self._persist_failed_run(db, run_id, error_code=exc.code)
            raise DomainError(502, exc.code, exc.message) from exc

        qualification = compute_qualification(
            result.extraction,
            has_valid_contact=has_valid_contact,
        )
        stored_extraction = StoredLeadExtraction(
            category=result.extraction.category,
            requirements=result.extraction.requirements,
            budget_inr=result.extraction.budget_inr,
            urgency=result.extraction.urgency,
            evidence_quotes=result.extraction.evidence_quotes,
            qualification=qualification,
        )

        # --- Transaction 2: Persist extraction, mark run succeeded, move lead to review ---
        try:
            persisted_run = self.run_repo.get_by_id(db, run_id)
            persisted_lead = self.lead_repo.get_by_id(db, event.lead_id)
            if persisted_run is None or persisted_lead is None:
                raise DomainError(
                    404,
                    "RUN_NOT_FOUND",
                    "Run or lead disappeared before extraction could be saved.",
                )
            now = datetime.now(timezone.utc)
            persisted_run.state = "succeeded"
            persisted_run.extraction = stored_extraction.model_dump(mode="json")
            persisted_run.latency_ms = result.latency_ms
            persisted_run.finished_at = now
            persisted_lead.status = "review"
            persisted_lead.updated_at = now
            db.commit()
        except DomainError:
            db.rollback()
            self._reconcile_running_run_failed(db, run_id)
            raise
        except SQLAlchemyError as exc:
            db.rollback()
            self._reconcile_running_run_failed(db, run_id)
            raise DomainError(
                500,
                "DB_WRITE_FAILED",
                "Failed to persist extraction results.",
            ) from exc

        db.refresh(persisted_run)
        return persisted_run

    def _persist_failed_run(
        self,
        db: Session,
        run_id: UUID,
        *,
        error_code: str,
    ) -> None:
        try:
            run = self.run_repo.get_by_id(db, run_id)
            if run is not None:
                run.state = "failed"
                run.error_code = error_code
                run.finished_at = datetime.now(timezone.utc)
                db.commit()
        except SQLAlchemyError:
            db.rollback()

    def get_run(self, db: Session, run_id: UUID) -> Run:
        run = self.run_repo.get_by_id(db, run_id)
        if run is None:
            raise DomainError(404, "RUN_NOT_FOUND", "Run not found.")
        return run
