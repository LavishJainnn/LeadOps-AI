from dataclasses import dataclass
from datetime import datetime, timezone
import time
from uuid import UUID

from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from app.ai.client import LLMNonRetryableError, LLMTransientError
from app.ai.embeddings import EmbeddingService
from app.ai.llm_service import LLMService
from app.ai.prompts import DRAFT_PROMPT_VERSION, EXTRACTION_PROMPT_VERSION
from app.config import Settings, get_settings
from app.exceptions import DomainError
from app.models.draft import Draft
from app.models.run import Run
from app.rag.context import ABSTENTION_ANSWER, assemble_context
from app.repositories.document_repository import DocumentRepository
from app.repositories.draft_repository import DraftRepository
from app.repositories.event_repository import EventRepository
from app.repositories.lead_repository import LeadRepository
from app.repositories.run_repository import RunRepository
from app.schemas.rag import CitationItem, RetrievedChunk
from app.services.extraction_service import ExtractionService
from app.services.knowledge_service import KnowledgeService


@dataclass(frozen=True)
class ProcessEventResult:
    """Result of end-to-end event processing (extract -> retrieve -> draft)."""

    run: Run
    draft: Draft
    abstained: bool
    clarification_needed: bool
    citations: list[CitationItem]


class ProcessingService:
    """Orchestrates two-step LLM extraction, active-corpus retrieval, and draft creation."""

    def __init__(
        self,
        *,
        event_repo: EventRepository | None = None,
        lead_repo: LeadRepository | None = None,
        run_repo: RunRepository | None = None,
        doc_repo: DocumentRepository | None = None,
        draft_repo: DraftRepository | None = None,
        llm_service: LLMService | None = None,
        embedding_service: EmbeddingService | None = None,
        settings: Settings | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.event_repo = event_repo or EventRepository()
        self.lead_repo = lead_repo or LeadRepository()
        self.run_repo = run_repo or RunRepository()
        self.doc_repo = doc_repo or DocumentRepository()
        self.draft_repo = draft_repo or DraftRepository()
        self.llm_service = llm_service
        self.embedding_service = embedding_service
        self.extraction_service = ExtractionService(
            event_repo=self.event_repo,
            lead_repo=self.lead_repo,
            run_repo=self.run_repo,
            llm_service=self.llm_service,
            settings=self.settings,
        )

    def _get_llm_service(self) -> LLMService:
        if self.llm_service is not None:
            return self.llm_service
        return LLMService(settings=self.settings)

    def _get_embedding_service(self) -> EmbeddingService:
        if self.embedding_service is not None:
            return self.embedding_service
        return EmbeddingService(settings=self.settings)

    @staticmethod
    def _build_retrieval_query(message: str, requirements: list[str]) -> str:
        clean_msg = message.strip()
        if not requirements:
            return clean_msg
        reqs_line = ", ".join(req.strip() for req in requirements if req.strip())
        return f"{clean_msg}\n\nRequirements: {reqs_line}" if reqs_line else clean_msg

    @staticmethod
    def _build_empty_retrieval_draft(qualification: str) -> tuple[str, bool, bool]:
        if qualification == "out_of_scope":
            return (
                "Thank you for reaching out. Your request appears outside our standard services, "
                "and I do not have approved information covering this enquiry.",
                True,
                False,
            )
        return (
            f"{ABSTENTION_ANSWER} Could you please share a few more details about your "
            "requirements so a team member can review and confirm?",
            True,
            True,
        )

    def process_event(self, db: Session, event_id: UUID) -> ProcessEventResult:
        """Execute extraction, retrieval, and grounded draft generation for an inbound event."""
        llm_service = self._get_llm_service()
        embedding_service = self._get_embedding_service()
        knowledge_service = KnowledgeService(
            doc_repo=self.doc_repo,
            embedding_service=embedding_service,
            llm_service=llm_service,
            settings=self.settings,
        )

        extract_ver = self.settings.extraction_prompt_version or EXTRACTION_PROMPT_VERSION
        draft_ver = self.settings.draft_prompt_version or DRAFT_PROMPT_VERSION
        combined_prompt_version = f"{extract_ver}+{draft_ver}"

        # --- Transaction 1: Validate preconditions and create run=running ---
        run, event, lead = self.extraction_service.start_running_run(
            db,
            event_id,
            model=llm_service.client.model,
            prompt_version=combined_prompt_version,
        )
        run_id = run.id
        lead_id = lead.id
        event_message = event.message
        has_valid_contact = lead.email is not None or lead.phone is not None

        pipeline_start = time.monotonic()

        # --- External Stage (outside any DB write transaction) ---
        try:
            extract_res = llm_service.extract_lead_requirements(event_message)
            stored_extraction = ExtractionService.build_stored_extraction(
                extract_res.extraction,
                has_valid_contact=has_valid_contact,
            )

            retrieval_query = self._build_retrieval_query(
                event_message, stored_extraction.requirements
            )
            try:
                retrieved_chunks = knowledge_service.retrieve_relevant_chunks(
                    db, query=retrieval_query
                )
            finally:
                # End any implicit read transaction before the second external LLM call.
                db.rollback()

            included_chunks: list[RetrievedChunk] = []
            if not retrieved_chunks:
                draft_body, abstained, clarification_needed = (
                    self._build_empty_retrieval_draft(stored_extraction.qualification)
                )
                citation_ids: list[str] = []
            else:
                context_xml, included_chunks = assemble_context(
                    retrieved_chunks,
                    max_chars=self.settings.rag_max_context_chars,
                )
                if not included_chunks:
                    draft_body, abstained, clarification_needed = (
                        self._build_empty_retrieval_draft(stored_extraction.qualification)
                    )
                    citation_ids = []
                else:
                    allowed_ids = {str(chunk.chunk_id) for chunk in included_chunks}
                    draft_res = llm_service.generate_lead_draft(
                        message=event_message,
                        extraction=stored_extraction,
                        context_xml=context_xml,
                        allowed_chunk_ids=allowed_ids,
                    )
                    draft_body = draft_res.body
                    citation_ids = draft_res.citation_chunk_ids
                    abstained = draft_res.abstained
                    clarification_needed = draft_res.clarification_needed
        except DomainError as exc:
            self.extraction_service.persist_failed_run(db, run_id, error_code=exc.code)
            raise
        except LLMTransientError as exc:
            self.extraction_service.persist_failed_run(db, run_id, error_code=exc.code)
            raise DomainError(503, exc.code, exc.message) from exc
        except LLMNonRetryableError as exc:
            self.extraction_service.persist_failed_run(db, run_id, error_code=exc.code)
            raise DomainError(502, exc.code, exc.message) from exc

        total_latency_ms = max(0, int((time.monotonic() - pipeline_start) * 1000))

        # --- Transaction 2: Persist extraction, supersede event pending drafts, insert draft, mark lead review ---
        try:
            persisted_run = self.run_repo.get_by_id(db, run_id)
            persisted_lead = self.lead_repo.get_by_id(db, lead_id)
            if persisted_run is None or persisted_lead is None:
                raise DomainError(
                    404,
                    "RUN_NOT_FOUND",
                    "Run or lead disappeared before processing results could be saved.",
                )

            now = datetime.now(timezone.utc)
            persisted_run.state = "succeeded"
            persisted_run.extraction = stored_extraction.model_dump(mode="json")
            persisted_run.latency_ms = total_latency_ms
            persisted_run.finished_at = now

            self.draft_repo.supersede_pending_for_event(db, event_id)

            new_draft = Draft(
                run_id=persisted_run.id,
                lead_id=persisted_lead.id,
                body=draft_body,
                citation_chunk_ids=citation_ids,
                status="pending",
                revision=1,
            )
            self.draft_repo.create(db, new_draft)

            persisted_lead.status = "review"
            persisted_lead.updated_at = now
            db.commit()
        except DomainError:
            db.rollback()
            self.extraction_service.reconcile_running_run_failed(db, run_id)
            raise
        except SQLAlchemyError as exc:
            db.rollback()
            self.extraction_service.reconcile_running_run_failed(db, run_id)
            raise DomainError(
                500,
                "DB_WRITE_FAILED",
                "Failed to persist processing results.",
            ) from exc

        db.refresh(persisted_run)
        db.refresh(new_draft)

        chunk_by_id = {str(chunk.chunk_id): chunk for chunk in included_chunks}
        citations = [
            CitationItem(
                chunk_id=chunk.chunk_id,
                document_id=chunk.document_id,
                title=chunk.title,
                source=chunk.source,
                version=chunk.version,
                page_number=chunk.page_number,
                excerpt=chunk.text,
                similarity=chunk.similarity,
            )
            for cid in citation_ids
            if (chunk := chunk_by_id.get(cid)) is not None
        ]

        return ProcessEventResult(
            run=persisted_run,
            draft=new_draft,
            abstained=abstained,
            clarification_needed=clarification_needed,
            citations=citations,
        )
