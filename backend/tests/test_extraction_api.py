from collections.abc import Generator
import json
from typing import Any
from uuid import UUID, uuid4

from fastapi.testclient import TestClient
import pytest
from sqlalchemy import create_engine, select
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.pool import StaticPool

from app.ai.client import LLMCallResult, LLMNonRetryableError, LLMTransientError
from app.ai.llm_service import LLMService
from app.api.runs import get_llm_service
from app.config import Settings
from app.db import get_db
from app.main import app
from app.models.draft import Draft
from app.models.event import Event
from app.models.lead import Lead
from app.models.review import Review
from app.models.run import Run
from app.models.user import User


class MockLLMClient:
    """Configurable mock LLM client for API extraction tests."""

    def __init__(self, outcomes: list[Any], model: str = "gemini-3.8-flash") -> None:
        self.outcomes = list(outcomes)
        self.model = model
        self.calls = 0

    def generate_structured_json(
        self,
        *,
        system_instruction: str,
        user_prompt: str,
        response_schema: type,
    ) -> LLMCallResult:
        self.calls += 1
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


@pytest.fixture()
def sqlite_session() -> Generator[Session, None, None]:
    """Isolated in-memory SQLite session for fast deterministic Phase 3 API tests."""
    sqlite_engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
        future=True,
    )
    phase3_tables = [
        User.__table__,
        Lead.__table__,
        Event.__table__,
        Run.__table__,
        Draft.__table__,
        Review.__table__,
    ]
    for table in phase3_tables:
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


def _make_client(sqlite_session: Session, llm_client: MockLLMClient) -> TestClient:
    def _override_db() -> Generator[Session, None, None]:
        yield sqlite_session

    def _override_llm() -> LLMService:
        return LLMService(
            client=llm_client,
            settings=Settings(
                gemini_api_key="test-key",
                llm_max_retries=1,
                llm_retry_base_delay_seconds=0.0,
            ),
            sleep_fn=lambda _s: None,
            random_fn=lambda: 0.0,
        )

    app.dependency_overrides[get_db] = _override_db
    app.dependency_overrides[get_llm_service] = _override_llm
    return TestClient(app)


def test_extract_endpoint_persists_extraction_and_qualification_ready(
    sqlite_session: Session,
) -> None:
    payload_json = json.dumps(
        {
            "category": "media",
            "requirements": ["podcast editing"],
            "budget_inr": 25000,
            "urgency": None,
            "evidence_quotes": ["Budget INR 25000 for podcast editing."],
        }
    )
    mock_client = MockLLMClient([LLMCallResult(raw_text=payload_json)])

    with _make_client(sqlite_session, mock_client) as client:
        ingest_resp = client.post(
            "/api/v1/ingest/web",
            json={
                "submission_id": "W-EX-1",
                "name": "Priya",
                "email": "priya@example.com",
                "message": "Budget INR 25000 for podcast editing.",
                "submitted_at": "2026-12-01T09:00:00Z",
            },
        )
        assert ingest_resp.status_code == 201
        event_id = ingest_resp.json()["event_id"]
        lead_id = ingest_resp.json()["lead_id"]

        extract_resp = client.post(f"/api/v1/events/{event_id}/extract")
        assert extract_resp.status_code == 200
        run_data = extract_resp.json()
        assert run_data["state"] == "succeeded"
        assert run_data["model"] == "gemini-3.8-flash"
        assert run_data["prompt_version"] == "extract-v1"
        assert run_data["error_code"] is None
        assert run_data["extraction"] == {
            "category": "media",
            "requirements": ["podcast editing"],
            "budget_inr": 25000,
            "urgency": None,
            "evidence_quotes": ["Budget INR 25000 for podcast editing."],
            "qualification": "ready",
        }

        get_run_resp = client.get(f"/api/v1/runs/{run_data['id']}")
        assert get_run_resp.status_code == 200
        assert get_run_resp.json()["id"] == run_data["id"]

        lead_detail = client.get(f"/api/v1/leads/{lead_id}").json()
        assert lead_detail["status"] == "review"
        assert lead_detail["latest_qualification"] == "ready"
        assert lead_detail["latest_extraction"]["budget_inr"] == 25000

    app.dependency_overrides.clear()


def test_extract_missing_contact_and_vague_message_qualify_as_needs_info(
    sqlite_session: Session,
) -> None:
    missing_contact_json = json.dumps(
        {
            "category": "tech",
            "requirements": ["website"],
            "budget_inr": None,
            "urgency": None,
            "evidence_quotes": ["Need a website"],
        }
    )
    vague_json = json.dumps(
        {
            "category": "unknown",
            "requirements": [],
            "budget_inr": None,
            "urgency": None,
            "evidence_quotes": [],
        }
    )
    mock_client = MockLLMClient(
        [
            LLMCallResult(raw_text=missing_contact_json),
            LLMCallResult(raw_text=vague_json),
        ]
    )

    with _make_client(sqlite_session, mock_client) as client:
        # Missing contact (email=None, phone=None) -> needs_info even with clear requirement
        r1 = client.post(
            "/api/v1/ingest/web",
            json={
                "submission_id": "W-NOCONTACT",
                "name": "No Contact",
                "message": "Need a website",
                "submitted_at": "2026-12-01T09:00:00Z",
            },
        )
        ex1 = client.post(f"/api/v1/events/{r1.json()['event_id']}/extract")
        assert ex1.status_code == 200
        assert ex1.json()["extraction"]["qualification"] == "needs_info"

        # Valid contact but vague message -> unknown + needs_info
        r2 = client.post(
            "/api/v1/ingest/web",
            json={
                "submission_id": "W-VAGUE",
                "email": "vague@example.com",
                "message": "Hello, can someone contact me?",
                "submitted_at": "2026-12-01T09:05:00Z",
            },
        )
        ex2 = client.post(f"/api/v1/events/{r2.json()['event_id']}/extract")
        assert ex2.status_code == 200
        assert ex2.json()["extraction"]["category"] == "unknown"
        assert ex2.json()["extraction"]["requirements"] == []
        assert ex2.json()["extraction"]["qualification"] == "needs_info"

    app.dependency_overrides.clear()


def test_extract_blocks_identity_conflict_and_concurrent_running_runs(
    sqlite_session: Session,
) -> None:
    mock_client = MockLLMClient([])

    with _make_client(sqlite_session, mock_client) as client:
        # Setup Lead A and Lead B, then conflicting event (H09)
        client.post(
            "/api/v1/ingest/web",
            json={
                "submission_id": "W-A",
                "email": "a@example.com",
                "message": "Need CRM",
                "submitted_at": "2026-12-01T09:00:00Z",
            },
        )
        b_resp = client.post(
            "/api/v1/ingest/whatsapp",
            json={
                "message_id": "M-B",
                "sender_phone": "+12025550222",
                "text": "Need workspace",
                "timestamp": "2026-12-01T09:01:00Z",
            },
        )
        b_event_id = b_resp.json()["event_id"]

        conflict_resp = client.post(
            "/api/v1/ingest/web",
            json={
                "submission_id": "W-CONF",
                "email": "a@example.com",
                "phone": "+12025550222",
                "message": "Mixed identity",
                "submitted_at": "2026-12-01T09:02:00Z",
            },
        )
        conflict_event_id = conflict_resp.json()["event_id"]

        h09_resp = client.post(f"/api/v1/events/{conflict_event_id}/extract")
        assert h09_resp.status_code == 409
        assert h09_resp.json()["detail"]["code"] == "IDENTITY_CONFLICT"
        assert mock_client.calls == 0

        # Simulate active running run for Lead B's event (F10)
        sqlite_session.add(
            Run(
                event_id=UUID(b_event_id),
                state="running",
                model="gemini-3.8-flash",
                prompt_version="extract-v1",
            )
        )
        sqlite_session.commit()

        f10_resp = client.post(f"/api/v1/events/{b_event_id}/extract")
        assert f10_resp.status_code == 409
        assert f10_resp.json()["detail"]["code"] == "RUN_ALREADY_RUNNING"
        assert mock_client.calls == 0

    app.dependency_overrides.clear()


@pytest.mark.parametrize(
    ("outcome", "expected_status", "expected_code"),
    [
        (
            LLMTransientError("PROVIDER_RATE_LIMITED", "Rate limited"),
            503,
            "PROVIDER_RATE_LIMITED",
        ),
        (
            LLMNonRetryableError("PROVIDER_AUTH_ERROR", "Auth failed"),
            502,
            "PROVIDER_AUTH_ERROR",
        ),
        (
            LLMNonRetryableError("MODEL_REFUSAL", "Refused"),
            502,
            "MODEL_REFUSAL",
        ),
        (
            LLMCallResult(
                raw_text=json.dumps(
                    {
                        "category": "tech",
                        "requirements": ["CRM"],
                        "budget_inr": None,
                        "urgency": None,
                        "evidence_quotes": ["Not in message"],
                    }
                )
            ),
            502,
            "INVALID_EXTRACTION_SCHEMA",
        ),
    ],
)
def test_extract_persists_failed_run_on_provider_or_schema_failure(
    sqlite_session: Session,
    outcome: Any,
    expected_status: int,
    expected_code: str,
) -> None:
    # Repeat transient error so retry limit is exhausted
    outcomes = [outcome, outcome] if isinstance(outcome, LLMTransientError) else [outcome]
    mock_client = MockLLMClient(outcomes)

    with _make_client(sqlite_session, mock_client) as client:
        ingest_resp = client.post(
            "/api/v1/ingest/web",
            json={
                "submission_id": f"W-FAIL-{expected_code}",
                "email": "fail@example.com",
                "message": "Need CRM automation.",
                "submitted_at": "2026-12-01T09:00:00Z",
            },
        )
        event_id = ingest_resp.json()["event_id"]

        resp = client.post(f"/api/v1/events/{event_id}/extract")
        assert resp.status_code == expected_status
        assert resp.json()["detail"]["code"] == expected_code

        runs = list(
            sqlite_session.scalars(select(Run).where(Run.event_id == UUID(event_id))).all()
        )
        assert len(runs) == 1
        assert runs[0].state == "failed"
        assert runs[0].error_code == expected_code
        assert runs[0].extraction is None

    app.dependency_overrides.clear()


def test_extract_reconciles_running_run_when_final_db_commit_fails(
    sqlite_session: Session,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    valid_json = json.dumps(
        {
            "category": "tech",
            "requirements": ["CRM automation"],
            "budget_inr": None,
            "urgency": None,
            "evidence_quotes": ["Need CRM automation."],
        }
    )
    mock_client = MockLLMClient([LLMCallResult(raw_text=valid_json)])

    with _make_client(sqlite_session, mock_client) as client:
        ingest_resp = client.post(
            "/api/v1/ingest/web",
            json={
                "submission_id": "W-DBFAIL",
                "email": "dbfail@example.com",
                "message": "Need CRM automation.",
                "submitted_at": "2026-12-01T09:00:00Z",
            },
        )
        event_id = ingest_resp.json()["event_id"]

        original_commit = sqlite_session.commit
        commit_calls = 0

        def fail_second_commit() -> None:
            nonlocal commit_calls
            commit_calls += 1
            if commit_calls == 2:
                raise SQLAlchemyError("simulated commit failure")
            original_commit()

        monkeypatch.setattr(sqlite_session, "commit", fail_second_commit)

        resp = client.post(f"/api/v1/events/{event_id}/extract")
        assert resp.status_code == 500
        assert resp.json()["detail"]["code"] == "DB_WRITE_FAILED"

        runs = list(
            sqlite_session.scalars(select(Run).where(Run.event_id == UUID(event_id))).all()
        )
        assert len(runs) == 1
        assert runs[0].state == "failed"
        assert runs[0].error_code == "DB_WRITE_FAILED"

    app.dependency_overrides.clear()


def test_extract_and_get_run_return_404_for_unknown_ids(sqlite_session: Session) -> None:
    mock_client = MockLLMClient([])
    with _make_client(sqlite_session, mock_client) as client:
        assert client.post(f"/api/v1/events/{uuid4()}/extract").status_code == 404
        assert client.get(f"/api/v1/runs/{uuid4()}").status_code == 404
    app.dependency_overrides.clear()
