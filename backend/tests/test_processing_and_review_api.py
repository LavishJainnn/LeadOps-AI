from collections.abc import Generator
import json
import math
from typing import Any
from uuid import UUID, uuid4

from fastapi.testclient import TestClient
import pytest
from sqlalchemy import create_engine, select
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.pool import StaticPool

from app.ai.client import LLMCallResult, LLMNonRetryableError, LLMTransientError
from app.ai.embeddings import EmbeddingService
from app.ai.llm_service import LLMService
from app.api.runs import get_llm_service
from app.config import Settings
from app.db import get_db
from app.dependencies.rag import get_document_repository, get_embedding_service
from app.main import app
from app.models.chunk import Chunk
from app.models.document import Document
from app.models.draft import Draft
from app.models.event import Event
from app.models.lead import Lead
from app.models.review import Review
from app.models.run import Run
from app.models.user import User
from app.rag.context import ABSTENTION_ANSWER
from app.repositories.document_repository import DocumentRepository
from app.schemas.rag import CitationItem, RetrievedChunk


def _cosine_similarity(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


class InMemoryChunkRepo(DocumentRepository):
    """Stores Document rows in SQLite while keeping vector chunks in memory."""

    def __init__(self) -> None:
        self.chunks_by_doc: dict[UUID, list[Chunk]] = {}
        self.chunks_by_id: dict[UUID, tuple[Chunk, UUID]] = {}

    def create_with_chunks(
        self, db: Session, document: Document, chunks: list[Chunk]
    ) -> Document:
        db.add(document)
        db.flush()
        stored: list[Chunk] = []
        for chunk in chunks:
            if chunk.id is None:
                chunk.id = uuid4()
            chunk.document_id = document.id
            stored.append(chunk)
            self.chunks_by_id[chunk.id] = (chunk, document.id)
        self.chunks_by_doc[document.id] = stored
        return document

    def search_active_chunks(
        self,
        db: Session,
        query_embedding: list[float],
        *,
        top_k: int,
        min_similarity: float,
        source: str | None = None,
    ) -> list[RetrievedChunk]:
        stmt = select(Document).where(Document.state == "active")
        if source is not None:
            stmt = stmt.where(Document.source == source)
        active_docs = {doc.id: doc for doc in db.scalars(stmt).all()}

        scored: list[RetrievedChunk] = []
        for doc_id, doc in active_docs.items():
            for chunk in self.chunks_by_doc.get(doc_id, []):
                sim = _cosine_similarity(query_embedding, list(chunk.embedding))
                if sim >= min_similarity:
                    scored.append(
                        RetrievedChunk(
                            chunk_id=chunk.id,
                            document_id=doc.id,
                            fixture_key=doc.fixture_key,
                            title=doc.title,
                            source=doc.source,
                            version=doc.version,
                            page_number=chunk.page_number,
                            text=chunk.text,
                            similarity=round(sim, 6),
                        )
                    )
        scored.sort(key=lambda item: item.similarity, reverse=True)
        return scored[:top_k]

    def get_chunks_with_documents_by_ids(
        self, db: Session, chunk_ids: list[UUID]
    ) -> dict[UUID, CitationItem]:
        if not chunk_ids:
            return {}
        doc_ids = {
            self.chunks_by_id[cid][1]
            for cid in chunk_ids
            if cid in self.chunks_by_id
        }
        docs_by_id = {
            doc.id: doc
            for doc in db.scalars(select(Document).where(Document.id.in_(doc_ids))).all()
        }
        result: dict[UUID, CitationItem] = {}
        for cid in chunk_ids:
            entry = self.chunks_by_id.get(cid)
            if entry is None:
                continue
            chunk, doc_id = entry
            doc = docs_by_id.get(doc_id)
            if doc is None:
                continue
            result[cid] = CitationItem(
                chunk_id=chunk.id,
                document_id=doc.id,
                title=doc.title,
                source=doc.source,
                version=doc.version,
                page_number=chunk.page_number,
                excerpt=chunk.text,
                similarity=None,
            )
        return result


class StubEmbeddingClient:
    """Deterministic keyword embedding stub."""

    TOPICS = [
        ("crm", "intake", "integration", "handoff", "discovery"),
        ("media", "podcast", "video", "content"),
        ("workspace", "coworking", "seats", "location"),
    ]

    def __init__(self, *, fail_with: Exception | None = None) -> None:
        self.model = "gemini-embedding-001"
        self.embedding_dim = len(self.TOPICS)
        self.fail_with = fail_with
        self.calls = 0

    def embed_texts(
        self,
        texts: list[str],
        *,
        task_type: str,
        title: str | None = None,
    ) -> list[list[float]]:
        self.calls += 1
        if self.fail_with is not None:
            raise self.fail_with
        vectors: list[list[float]] = []
        for text in texts:
            lowered = text.lower()
            vectors.append(
                [float(sum(1 for kw in kws if kw in lowered)) for kws in self.TOPICS]
            )
        return vectors


class ScriptedLLMClient:
    """Configurable LLM stub returning scripted outcomes or handling prompts dynamically."""

    def __init__(self, handler: Any, model: str = "gemini-3.8-flash") -> None:
        self.handler = handler
        self.model = model
        self.calls = 0
        self.prompts: list[str] = []

    def generate_structured_json(
        self,
        *,
        system_instruction: str,
        user_prompt: str,
        response_schema: type,
    ) -> LLMCallResult:
        self.calls += 1
        self.prompts.append(user_prompt)
        outcome = self.handler(system_instruction, user_prompt, self.calls)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


@pytest.fixture()
def sqlite_phase5_session() -> Generator[Session, None, None]:
    sqlite_engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
        future=True,
    )
    tables = [
        User.__table__,
        Lead.__table__,
        Event.__table__,
        Document.__table__,
        Run.__table__,
        Draft.__table__,
        Review.__table__,
    ]
    for table in tables:
        table.create(bind=sqlite_engine)

    TestingSessionLocal = sessionmaker(
        bind=sqlite_engine,
        autoflush=False,
        autocommit=False,
        expire_on_commit=False,
    )
    session = TestingSessionLocal()
    try:
        yield session
    finally:
        session.close()
        sqlite_engine.dispose()


def _make_client(
    db_session: Session,
    *,
    repo: InMemoryChunkRepo,
    embed_client: StubEmbeddingClient,
    llm_client: ScriptedLLMClient,
    max_retries: int = 1,
) -> TestClient:
    settings = Settings(
        gemini_api_key="test-key",
        embedding_dim=embed_client.embedding_dim,
        llm_max_retries=max_retries,
        llm_retry_base_delay_seconds=0.0,
        retrieval_k=5,
        similarity_min=0.35,
    )

    app.dependency_overrides[get_db] = lambda: (yield db_session)
    app.dependency_overrides[get_document_repository] = lambda: repo
    app.dependency_overrides[get_embedding_service] = lambda: EmbeddingService(
        client=embed_client,
        settings=settings,
        sleep_fn=lambda _s: None,
        random_fn=lambda: 0.0,
    )
    app.dependency_overrides[get_llm_service] = lambda: LLMService(
        client=llm_client,
        settings=settings,
        sleep_fn=lambda _s: None,
        random_fn=lambda: 0.0,
    )
    return TestClient(app)


def _extract_first_chunk_id(user_prompt: str) -> str:
    marker = '<source_chunk id="'
    start = user_prompt.index(marker) + len(marker)
    return user_prompt[start : user_prompt.index('"', start)]


def _seed_active_crm_doc(client: TestClient) -> str:
    up = client.post(
        "/api/v1/documents",
        data={"title": "CRM Discovery Guide", "source": "policy://crm"},
        files={
            "file": (
                "crm.txt",
                b"CRM discovery covers lead intake, duplicate detection, and CRM handoff.",
                "text/plain",
            )
        },
    )
    assert up.status_code == 201
    doc_id = up.json()["id"]
    act = client.post(f"/api/v1/documents/{doc_id}/activate")
    assert act.status_code == 200
    return doc_id


def test_end_to_end_process_review_audit_export_and_historical_citations(
    sqlite_phase5_session: Session,
) -> None:
    repo = InMemoryChunkRepo()
    embed_client = StubEmbeddingClient()

    def handler(_sys: str, user_prompt: str, _call: int) -> LLMCallResult:
        if "<extracted_facts>" not in user_prompt:
            return LLMCallResult(
                raw_text=json.dumps(
                    {
                        "category": "tech",
                        "requirements": ["CRM automation"],
                        "budget_inr": None,
                        "urgency": None,
                        "evidence_quotes": ["Need CRM automation for 100 leads."],
                    }
                )
            )
        cid = _extract_first_chunk_id(user_prompt)
        return LLMCallResult(
            raw_text=json.dumps(
                {
                    "body": "Our CRM discovery covers lead intake, duplicate detection, and CRM handoff.",
                    "citation_chunk_ids": [cid],
                    "abstained": False,
                    "clarification_needed": False,
                }
            )
        )

    llm_client = ScriptedLLMClient(handler)

    with _make_client(
        sqlite_phase5_session, repo=repo, embed_client=embed_client, llm_client=llm_client
    ) as client:
        doc_id = _seed_active_crm_doc(client)

        ingest = client.post(
            "/api/v1/ingest/web",
            json={
                "submission_id": "W-P5-1",
                "name": "Ananya Rao",
                "email": "ananya@example.com",
                "message": "Need CRM automation for 100 leads.",
                "submitted_at": "2026-12-01T09:00:00Z",
            },
        )
        assert ingest.status_code == 201
        event_id = ingest.json()["event_id"]
        lead_id = ingest.json()["lead_id"]

        # Process event -> extraction + retrieval + pending draft + lead status review
        proc = client.post(f"/api/v1/events/{event_id}/process")
        assert proc.status_code == 200
        proc_data = proc.json()
        draft_id = proc_data["draft_id"]
        assert proc_data["abstained"] is False
        assert proc_data["clarification_needed"] is False
        assert proc_data["run"]["state"] == "succeeded"
        assert proc_data["draft"]["status"] == "pending"
        assert proc_data["draft"]["revision"] == 1
        assert len(proc_data["draft"]["citations"]) == 1
        assert proc_data["draft"]["citations"][0]["document_id"] == doc_id

        # Lead moved to review and exposes latest_drafts
        lead_detail = client.get(f"/api/v1/leads/{lead_id}").json()
        assert lead_detail["status"] == "review"
        assert len(lead_detail["latest_drafts"]) == 1

        # Review queue lists pending draft with side-by-side citations and extraction
        queue = client.get("/api/v1/drafts?status=pending").json()
        assert queue["total"] == 1
        assert queue["items"][0]["id"] == draft_id
        assert queue["items"][0]["lead_email"] == "ananya@example.com"
        assert queue["items"][0]["extraction"]["qualification"] == "ready"
        assert len(queue["items"][0]["citations"]) == 1

        # H05: Pending draft export blocked with 409
        pending_export = client.get(f"/api/v1/drafts/{draft_id}/export")
        assert pending_export.status_code == 409
        assert pending_export.json()["detail"]["code"] == "DRAFT_NOT_APPROVED"

        # Retire the document version; historical citations must still resolve
        retire = client.post(f"/api/v1/documents/{doc_id}/retire")
        assert retire.status_code == 200
        detail_after_retire = client.get(f"/api/v1/drafts/{draft_id}").json()
        assert len(detail_after_retire["citations"]) == 1
        assert detail_after_retire["citations"][0]["title"] == "CRM Discovery Guide"

        # H01: Reviewer approves draft at revision 1
        approve = client.post(
            f"/api/v1/drafts/{draft_id}/review",
            headers={"X-User-Role": "reviewer"},
            json={"decision": "approve", "revision": 1},
        )
        assert approve.status_code == 200
        app_data = approve.json()
        assert app_data["status"] == "approved"
        assert app_data["revision"] == 2
        assert app_data["lead_status"] == "approved"
        assert len(app_data["reviews"]) == 1
        assert app_data["reviews"][0]["decision"] == "approve"
        assert (
            app_data["reviews"][0]["original_body"]
            == app_data["reviews"][0]["final_body"]
        )

        # H06: Export approved draft -> 200 with approved text only
        exported = client.get(f"/api/v1/drafts/{draft_id}/export")
        assert exported.status_code == 200
        exp_data = exported.json()
        assert exp_data["status"] == "approved"
        assert exp_data["handoff_mode"] == "simulated"
        assert exp_data["body"] == app_data["body"]

        # H07: Reviewing an already-approved draft -> 409
        re_review = client.post(
            f"/api/v1/drafts/{draft_id}/review",
            headers={"X-User-Role": "reviewer"},
            json={"decision": "approve", "revision": 2},
        )
        assert re_review.status_code == 409
        assert re_review.json()["detail"]["code"] == "INVALID_DRAFT_STATE"

    app.dependency_overrides.clear()


def test_review_edit_approve_reject_stale_revision_and_concurrency_cases(
    sqlite_phase5_session: Session,
) -> None:
    repo = InMemoryChunkRepo()
    embed_client = StubEmbeddingClient()

    def handler(_sys: str, user_prompt: str, _call: int) -> LLMCallResult:
        if "<extracted_facts>" not in user_prompt:
            return LLMCallResult(
                raw_text=json.dumps(
                    {
                        "category": "tech",
                        "requirements": ["CRM integration"],
                        "budget_inr": None,
                        "urgency": None,
                        "evidence_quotes": ["Need CRM integration."],
                    }
                )
            )
        cid = _extract_first_chunk_id(user_prompt)
        return LLMCallResult(
            raw_text=json.dumps(
                {
                    "body": "Original AI draft body.",
                    "citation_chunk_ids": [cid],
                    "abstained": False,
                    "clarification_needed": False,
                }
            )
        )

    llm_client = ScriptedLLMClient(handler)

    with _make_client(
        sqlite_phase5_session, repo=repo, embed_client=embed_client, llm_client=llm_client
    ) as client:
        _seed_active_crm_doc(client)

        # Lead 1 for edit_approve (H02)
        e1 = client.post(
            "/api/v1/ingest/web",
            json={
                "submission_id": "W-REV-1",
                "email": "rev1@example.com",
                "message": "Need CRM integration.",
                "submitted_at": "2026-12-01T09:00:00Z",
            },
        ).json()["event_id"]
        d1_id = client.post(f"/api/v1/events/{e1}/process").json()["draft_id"]

        # H04: Stale revision rejected with 409
        stale = client.post(
            f"/api/v1/drafts/{d1_id}/review",
            json={"decision": "approve", "revision": 2},
        )
        assert stale.status_code == 409
        assert stale.json()["detail"]["code"] == "STALE_DRAFT_REVISION"

        # H02: edit_approve saves both original_body and final_body
        edited = client.post(
            f"/api/v1/drafts/{d1_id}/review",
            headers={"X-User-Role": "reviewer"},
            json={
                "decision": "edit_approve",
                "revision": 1,
                "edited_body": "Human-edited CRM discovery reply.",
            },
        )
        assert edited.status_code == 200
        ed_data = edited.json()
        assert ed_data["status"] == "approved"
        assert ed_data["body"] == "Human-edited CRM discovery reply."
        assert ed_data["reviews"][0]["original_body"] == "Original AI draft body."
        assert (
            ed_data["reviews"][0]["final_body"] == "Human-edited CRM discovery reply."
        )
        assert (
            client.get(f"/api/v1/drafts/{d1_id}/export").json()["body"]
            == "Human-edited CRM discovery reply."
        )

        # Lead 2 for reject (H03, H11) and simulated concurrent approval (H12)
        ing2 = client.post(
            "/api/v1/ingest/web",
            json={
                "submission_id": "W-REV-2",
                "email": "rev2@example.com",
                "message": "Need CRM integration.",
                "submitted_at": "2026-12-01T09:05:00Z",
            },
        ).json()
        d2_id = client.post(f"/api/v1/events/{ing2['event_id']}/process").json()[
            "draft_id"
        ]

        # H03: Reject without reason -> 422, draft stays pending
        bad_reject = client.post(
            f"/api/v1/drafts/{d2_id}/review",
            json={"decision": "reject", "revision": 1},
        )
        assert bad_reject.status_code == 422
        assert client.get(f"/api/v1/drafts/{d2_id}").json()["status"] == "pending"

        # H11: Reject with reason -> 200, lead rejected, export blocked with 409
        good_reject = client.post(
            f"/api/v1/drafts/{d2_id}/review",
            headers={"X-User-Role": "reviewer"},
            json={
                "decision": "reject",
                "revision": 1,
                "reason": "Missing scope details",
            },
        )
        assert good_reject.status_code == 200
        rej_data = good_reject.json()
        assert rej_data["status"] == "rejected"
        assert rej_data["lead_status"] == "rejected"
        assert rej_data["reviews"][0]["final_body"] is None
        assert rej_data["reviews"][0]["reason"] == "Missing scope details"
        assert client.get(f"/api/v1/drafts/{d2_id}/export").status_code == 409

        # H12: Second approval at revision 1 after first approval -> 409, single audit row
        ing3 = client.post(
            "/api/v1/ingest/web",
            json={
                "submission_id": "W-REV-3",
                "email": "rev3@example.com",
                "message": "Need CRM integration.",
                "submitted_at": "2026-12-01T09:10:00Z",
            },
        ).json()
        d3_id = client.post(f"/api/v1/events/{ing3['event_id']}/process").json()[
            "draft_id"
        ]
        first_ok = client.post(
            f"/api/v1/drafts/{d3_id}/review",
            json={"decision": "approve", "revision": 1},
        )
        second_conflict = client.post(
            f"/api/v1/drafts/{d3_id}/review",
            json={"decision": "approve", "revision": 1},
        )
        assert first_ok.status_code == 200
        assert second_conflict.status_code == 409
        audit_rows = list(
            sqlite_phase5_session.scalars(
                select(Review).where(Review.draft_id == UUID(d3_id))
            ).all()
        )
        assert len(audit_rows) == 1

    app.dependency_overrides.clear()


def test_reprocessing_supersedes_only_event_pending_drafts_and_retains_approved(
    sqlite_phase5_session: Session,
) -> None:
    repo = InMemoryChunkRepo()
    embed_client = StubEmbeddingClient()
    draft_counter = {"n": 0}

    def handler(_sys: str, user_prompt: str, _call: int) -> LLMCallResult:
        if "<extracted_facts>" not in user_prompt:
            return LLMCallResult(
                raw_text=json.dumps(
                    {
                        "category": "tech",
                        "requirements": ["CRM integration"],
                        "budget_inr": None,
                        "urgency": None,
                        "evidence_quotes": ["Need CRM integration."],
                    }
                )
            )
        draft_counter["n"] += 1
        cid = _extract_first_chunk_id(user_prompt)
        return LLMCallResult(
            raw_text=json.dumps(
                {
                    "body": f"Draft version {draft_counter['n']}.",
                    "citation_chunk_ids": [cid],
                    "abstained": False,
                    "clarification_needed": False,
                }
            )
        )

    llm_client = ScriptedLLMClient(handler)

    with _make_client(
        sqlite_phase5_session, repo=repo, embed_client=embed_client, llm_client=llm_client
    ) as client:
        _seed_active_crm_doc(client)

        e1 = client.post(
            "/api/v1/ingest/web",
            json={
                "submission_id": "W-REPROC-1",
                "email": "reproc@example.com",
                "message": "Need CRM integration.",
                "submitted_at": "2026-12-01T09:00:00Z",
            },
        ).json()["event_id"]

        # Second event for the same lead
        ing2 = client.post(
            "/api/v1/ingest/email",
            json={
                "message_id": "E-REPROC-2",
                "from_email": "reproc@example.com",
                "subject": "CRM follow up",
                "body": "Need CRM integration.",
                "received_at": "2026-12-01T09:05:00Z",
            },
        ).json()
        e2 = ing2["event_id"]
        lead_id = ing2["lead_id"]

        d1_id = client.post(f"/api/v1/events/{e1}/process").json()["draft_id"]
        d2_other_event_id = client.post(f"/api/v1/events/{e2}/process").json()[
            "draft_id"
        ]

        # Reprocess e1 -> d1 becomes superseded, d2_other_event stays pending!
        reproc_1 = client.post(f"/api/v1/events/{e1}/process").json()
        d1_v2_id = reproc_1["draft_id"]
        assert client.get(f"/api/v1/drafts/{d1_id}").json()["status"] == "superseded"
        assert (
            client.get(f"/api/v1/drafts/{d2_other_event_id}").json()["status"]
            == "pending"
        )
        assert client.get(f"/api/v1/drafts/{d1_v2_id}").json()["status"] == "pending"

        # Approve d1_v2, then reprocess e1 again -> approved d1_v2 remains approved history, lead returns to review
        assert (
            client.post(
                f"/api/v1/drafts/{d1_v2_id}/review",
                json={"decision": "approve", "revision": 1},
            ).status_code
            == 200
        )
        assert client.get(f"/api/v1/leads/{lead_id}").json()["status"] == "approved"

        reproc_2 = client.post(f"/api/v1/events/{e1}/process").json()
        d1_v3_id = reproc_2["draft_id"]
        assert client.get(f"/api/v1/drafts/{d1_v2_id}").json()["status"] == "approved"
        assert client.get(f"/api/v1/drafts/{d1_v3_id}").json()["status"] == "pending"
        assert client.get(f"/api/v1/leads/{lead_id}").json()["status"] == "review"

    app.dependency_overrides.clear()


def test_process_faults_empty_retrieval_and_db_failure_reconciliation(
    sqlite_phase5_session: Session,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    repo = InMemoryChunkRepo()
    embed_client = StubEmbeddingClient()

    def empty_retrieval_handler(_sys: str, user_prompt: str, _call: int) -> LLMCallResult:
        if "<extracted_facts>" in user_prompt:
            raise AssertionError("Draft LLM should not be called when retrieval is empty")
        return LLMCallResult(
            raw_text=json.dumps(
                {
                    "category": "tech",
                    "requirements": ["CRM automation"],
                    "budget_inr": None,
                    "urgency": None,
                    "evidence_quotes": ["Need CRM automation."],
                }
            )
        )

    llm_client = ScriptedLLMClient(empty_retrieval_handler)

    with _make_client(
        sqlite_phase5_session, repo=repo, embed_client=embed_client, llm_client=llm_client
    ) as client:
        # F08: Empty retrieval (no active docs) -> abstaining clarification draft, 1 LLM call
        e_empty = client.post(
            "/api/v1/ingest/web",
            json={
                "submission_id": "W-F08",
                "email": "f08@example.com",
                "message": "Need CRM automation.",
                "submitted_at": "2026-12-01T09:00:00Z",
            },
        ).json()["event_id"]

        f08 = client.post(f"/api/v1/events/{e_empty}/process")
        assert f08.status_code == 200
        f08_data = f08.json()
        assert f08_data["abstained"] is True
        assert f08_data["clarification_needed"] is True
        assert f08_data["draft"]["citation_chunk_ids"] == []
        assert ABSTENTION_ANSWER in f08_data["draft"]["body"]
        assert llm_client.calls == 1
        existing_draft_id = f08_data["draft_id"]

        # Activate a doc for subsequent fault tests
        _seed_active_crm_doc(client)

        # F02: Provider 429 on draft step -> 503, failed run, earlier pending draft retained!
        def fail_429_draft(_sys: str, user_prompt: str, _call: int) -> LLMCallResult:
            if "<extracted_facts>" not in user_prompt:
                return LLMCallResult(
                    raw_text=json.dumps(
                        {
                            "category": "tech",
                            "requirements": ["CRM automation"],
                            "budget_inr": None,
                            "urgency": None,
                            "evidence_quotes": ["Need CRM automation."],
                        }
                    )
                )
            raise LLMTransientError("PROVIDER_RATE_LIMITED", "429 limit")

        llm_client.handler = fail_429_draft
        f02 = client.post(f"/api/v1/events/{e_empty}/process")
        assert f02.status_code == 503
        assert f02.json()["detail"]["code"] == "PROVIDER_RATE_LIMITED"
        assert (
            client.get(f"/api/v1/drafts/{existing_draft_id}").json()["status"]
            == "pending"
        )

        # F05: Unknown chunk ID in draft -> 502, failed run, no new draft created
        def bad_cit_draft(_sys: str, user_prompt: str, _call: int) -> LLMCallResult:
            if "<extracted_facts>" not in user_prompt:
                return LLMCallResult(
                    raw_text=json.dumps(
                        {
                            "category": "tech",
                            "requirements": ["CRM automation"],
                            "budget_inr": None,
                            "urgency": None,
                            "evidence_quotes": ["Need CRM automation."],
                        }
                    )
                )
            return LLMCallResult(
                raw_text=json.dumps(
                    {
                        "body": "Hallucinated citation draft.",
                        "citation_chunk_ids": [str(uuid4())],
                        "abstained": False,
                        "clarification_needed": False,
                    }
                )
            )

        llm_client.handler = bad_cit_draft
        f05 = client.post(f"/api/v1/events/{e_empty}/process")
        assert f05.status_code == 502
        assert f05.json()["detail"]["code"] == "INVALID_CITATION_ID"

        # F03: Provider 401 -> 502 without retry
        llm_client.handler = lambda _s, _u, _c: LLMNonRetryableError(
            "PROVIDER_AUTH_ERROR", "Unauthorized"
        )
        calls_before = llm_client.calls
        f03 = client.post(f"/api/v1/events/{e_empty}/process")
        assert f03.status_code == 502
        assert llm_client.calls - calls_before == 1

        # H09: Identity conflict event -> 409 with zero LLM calls
        client.post(
            "/api/v1/ingest/whatsapp",
            json={
                "message_id": "M-CONF",
                "sender_phone": "+12025550999",
                "text": "Need workspace",
                "timestamp": "2026-12-01T09:00:00Z",
            },
        )
        conf_event = client.post(
            "/api/v1/ingest/web",
            json={
                "submission_id": "W-CONF-P5",
                "email": "f08@example.com",
                "phone": "+12025550999",
                "message": "Conflict message",
                "submitted_at": "2026-12-01T09:05:00Z",
            },
        ).json()["event_id"]
        calls_before_h09 = llm_client.calls
        h09 = client.post(f"/api/v1/events/{conf_event}/process")
        assert h09.status_code == 409
        assert h09.json()["detail"]["code"] == "IDENTITY_CONFLICT"
        assert llm_client.calls == calls_before_h09

        # F10: Concurrent process while run=running -> 409
        sqlite_phase5_session.add(
            Run(
                event_id=UUID(e_empty),
                state="running",
                model="gemini-3.8-flash",
                prompt_version="extract-v1+draft-v1",
            )
        )
        sqlite_phase5_session.commit()
        f10 = client.post(f"/api/v1/events/{e_empty}/process")
        assert f10.status_code == 409
        assert f10.json()["detail"]["code"] == "RUN_ALREADY_RUNNING"

    app.dependency_overrides.clear()

    # F07: DB commit failure during Tx2 rolls back draft and reconciles running run to failed
    def ok_both(_sys: str, user_prompt: str, _call: int) -> LLMCallResult:
        if "<extracted_facts>" not in user_prompt:
            return LLMCallResult(
                raw_text=json.dumps(
                    {
                        "category": "tech",
                        "requirements": ["CRM automation"],
                        "budget_inr": None,
                        "urgency": None,
                        "evidence_quotes": ["Need CRM automation."],
                    }
                )
            )
        cid = _extract_first_chunk_id(user_prompt)
        return LLMCallResult(
            raw_text=json.dumps(
                {
                    "body": "Valid CRM reply.",
                    "citation_chunk_ids": [cid],
                    "abstained": False,
                    "clarification_needed": False,
                }
            )
        )

    llm_f07 = ScriptedLLMClient(ok_both)
    with _make_client(
        sqlite_phase5_session, repo=repo, embed_client=embed_client, llm_client=llm_f07
    ) as client:
        e_f07 = client.post(
            "/api/v1/ingest/web",
            json={
                "submission_id": "W-F07",
                "email": "f07@example.com",
                "message": "Need CRM automation.",
                "submitted_at": "2026-12-01T09:10:00Z",
            },
        ).json()["event_id"]

        original_commit = sqlite_phase5_session.commit
        commit_count = 0

        def fail_second_commit() -> None:
            nonlocal commit_count
            commit_count += 1
            if commit_count == 2:
                raise SQLAlchemyError("simulated tx2 commit failure")
            original_commit()

        monkeypatch.setattr(sqlite_phase5_session, "commit", fail_second_commit)

        f07_resp = client.post(f"/api/v1/events/{e_f07}/process")
        assert f07_resp.status_code == 500
        assert f07_resp.json()["detail"]["code"] == "DB_WRITE_FAILED"

        runs = list(
            sqlite_phase5_session.scalars(
                select(Run).where(Run.event_id == UUID(e_f07))
            ).all()
        )
        assert len(runs) == 1
        assert runs[0].state == "failed"
        assert runs[0].error_code == "DB_WRITE_FAILED"
        drafts = list(
            sqlite_phase5_session.scalars(
                select(Draft).where(Draft.run_id == runs[0].id)
            ).all()
        )
        assert drafts == []

    app.dependency_overrides.clear()
