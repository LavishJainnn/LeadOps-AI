from collections.abc import Generator
import json

from fastapi.testclient import TestClient
import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.pool import StaticPool

from app.ai.client import LLMTransientError
from app.ai.embeddings import EmbeddingService
from app.ai.llm_service import LLMService
from app.api.runs import get_llm_service
from app.config import Settings
from app.db import get_db
from app.dependencies.rag import get_document_repository, get_embedding_service
from app.main import app
from app.models.document import Document
from app.models.draft import Draft
from app.models.event import Event
from app.models.lead import Lead
from app.models.review import Review
from app.models.run import Run
from app.models.user import User
from tests.test_processing_and_review_api import (
    InMemoryChunkRepo,
    ScriptedLLMClient,
    StubEmbeddingClient,
)


@pytest.fixture()
def sqlite_phase7_session() -> Generator[Session, None, None]:
    sqlite_engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
        future=True,
    )
    for table in [
        User.__table__,
        Lead.__table__,
        Event.__table__,
        Document.__table__,
        Run.__table__,
        Draft.__table__,
        Review.__table__,
    ]:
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


def test_cors_events_conflict_list_date_filter_and_latest_run(
    sqlite_phase7_session: Session,
) -> None:
    repo = InMemoryChunkRepo()
    embed_client = StubEmbeddingClient()
    llm_client = ScriptedLLMClient(
        lambda _s, _u, _c: LLMTransientError("PROVIDER_RATE_LIMITED", "429")
    )
    settings = Settings(
        gemini_api_key="test-key",
        embedding_dim=embed_client.embedding_dim,
        llm_max_retries=0,
        llm_retry_base_delay_seconds=0.0,
    )

    app.dependency_overrides[get_db] = lambda: (yield sqlite_phase7_session)
    app.dependency_overrides[get_document_repository] = lambda: repo
    app.dependency_overrides[get_embedding_service] = lambda: EmbeddingService(
        client=embed_client, settings=settings, sleep_fn=lambda _s: None
    )
    app.dependency_overrides[get_llm_service] = lambda: LLMService(
        client=llm_client, settings=settings, sleep_fn=lambda _s: None
    )

    with TestClient(app) as client:
        # CORS preflight check for Vite dev origin
        preflight = client.options(
            "/api/v1/leads",
            headers={
                "Origin": "http://localhost:5173",
                "Access-Control-Request-Method": "GET",
            },
        )
        assert preflight.status_code == 200
        assert (
            preflight.headers.get("access-control-allow-origin")
            == "http://localhost:5173"
        )

        # Ingest Lead A and Lead B, then an identity conflict event
        lead_a = client.post(
            "/api/v1/ingest/web",
            json={
                "submission_id": "W-P7-A",
                "name": "Lead A",
                "email": "a@example.com",
                "message": "Need CRM",
                "submitted_at": "2026-12-01T09:00:00Z",
            },
        ).json()
        client.post(
            "/api/v1/ingest/whatsapp",
            json={
                "message_id": "M-P7-B",
                "sender_phone": "+12025550777",
                "text": "Need workspace",
                "timestamp": "2026-12-01T09:05:00Z",
            },
        )
        client.post(
            "/api/v1/ingest/web",
            json={
                "submission_id": "W-P7-CONF",
                "email": "a@example.com",
                "phone": "+12025550777",
                "message": "Conflicting identity",
                "submitted_at": "2026-12-01T09:10:00Z",
            },
        )

        # GET /api/v1/events?identity_conflict=true lists conflict without raw_payload
        conflicts = client.get("/api/v1/events?identity_conflict=true")
        assert conflicts.status_code == 200
        cdata = conflicts.json()
        assert cdata["total"] == 1
        assert cdata["items"][0]["external_id"] == "W-P7-CONF"
        assert cdata["items"][0]["lead_id"] is None
        assert "raw_payload" not in cdata["items"][0]

        # Date filtering on GET /api/v1/leads
        future_leads = client.get(
            "/api/v1/leads?date_from=2099-01-01T00:00:00Z"
        ).json()
        assert future_leads["total"] == 0
        all_leads = client.get(
            "/api/v1/leads?date_from=2020-01-01T00:00:00Z"
        ).json()
        assert all_leads["total"] == 2

        # Failed run is surfaced on LeadDetailResponse.latest_run
        proc_fail = client.post(f"/api/v1/events/{lead_a['event_id']}/process")
        assert proc_fail.status_code == 503

        detail = client.get(f"/api/v1/leads/{lead_a['lead_id']}").json()
        assert detail["latest_run"] is not None
        assert detail["latest_run"]["state"] == "failed"
        assert detail["latest_run"]["error_code"] == "PROVIDER_RATE_LIMITED"
        assert detail["latest_extraction"] is None

        # Successful run updates latest_run to succeeded
        llm_client.handler = lambda _s, _u, _c: type(
            "Res",
            (),
            {
                "raw_text": json.dumps(
                    {
                        "category": "tech",
                        "requirements": ["CRM"],
                        "budget_inr": None,
                        "urgency": None,
                        "evidence_quotes": ["Need CRM"],
                    }
                ),
                "input_tokens": 10,
                "output_tokens": 10,
                "finish_reason": "STOP",
            },
        )()
        proc_ok = client.post(f"/api/v1/events/{lead_a['event_id']}/process")
        assert proc_ok.status_code == 200
        detail_after = client.get(f"/api/v1/leads/{lead_a['lead_id']}").json()
        assert detail_after["latest_run"]["state"] == "succeeded"

    app.dependency_overrides.clear()
