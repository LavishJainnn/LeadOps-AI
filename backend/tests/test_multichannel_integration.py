from collections.abc import Generator
import json
from pathlib import Path
from typing import Any
from uuid import UUID

from fastapi.testclient import TestClient
import pytest
from sqlalchemy import create_engine, func, select
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.pool import StaticPool

from app.db import get_db
from app.main import app
from app.models.draft import Draft
from app.models.event import Event
from app.models.lead import Lead
from app.models.review import Review
from app.models.run import Run
from app.models.user import User

DATASET_PATH = (
    Path(__file__).resolve().parents[2] / "test datasets" / "channel_cases.jsonl"
)


@pytest.fixture()
def sqlite_multichannel_session() -> Generator[Session, None, None]:
    """Isolated in-memory SQLite session for offline multichannel integration tests."""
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


@pytest.fixture()
def multichannel_client(
    sqlite_multichannel_session: Session,
) -> Generator[TestClient, None, None]:
    def _override_get_db() -> Generator[Session, None, None]:
        yield sqlite_multichannel_session

    app.dependency_overrides[get_db] = _override_get_db
    with TestClient(app) as test_client:
        yield test_client
    app.dependency_overrides.clear()


def test_multichannel_and_csv_import_routes_registered_in_openapi(
    multichannel_client: TestClient,
) -> None:
    paths = multichannel_client.get("/openapi.json").json()["paths"]
    assert "/api/v1/ingest/web" in paths
    assert "/api/v1/ingest/{channel}" in paths
    assert "/api/v1/imports/csv" in paths


def test_replay_channel_cases_dataset_across_all_four_channels(
    multichannel_client: TestClient,
) -> None:
    """Replay all 16 fixtures in test datasets/channel_cases.jsonl across web, email, whatsapp, csv."""
    cases = [
        json.loads(line)
        for line in DATASET_PATH.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(cases) == 16

    lead_aliases: dict[str, str] = {}
    for case in cases:
        case_id = case["case_id"]
        channel = case["channel"]
        payload = case["payload"]
        expected = case["expected"]

        resp = multichannel_client.post(f"/api/v1/ingest/{channel}", json=payload)
        assert resp.status_code == expected["status"], f"{case_id}: {resp.text}"

        if expected["status"] in (200, 201):
            body = resp.json()
            assert body["duplicate"] is expected["duplicate"], case_id
            assert body["identity_conflict"] is expected["identity_conflict"], case_id

            expected_ref = expected["lead_ref"]
            if expected_ref is None:
                assert body["lead_id"] is None, case_id
            else:
                assert body["lead_id"] is not None, case_id
                if expected_ref in lead_aliases:
                    assert body["lead_id"] == lead_aliases[expected_ref], case_id
                else:
                    assert body["lead_id"] not in lead_aliases.values(), case_id
                    lead_aliases[expected_ref] = body["lead_id"]

    assert set(lead_aliases.keys()) == {"L1", "L2", "L3", "L4", "L5"}


@pytest.mark.parametrize(
    ("channel", "initial_payload", "canonical_replay_payload", "mutated_payload", "expected_msg"),
    [
        (
            "web",
            {
                "submission_id": "DUP-W1",
                "name": "Aarav Mehta",
                "email": "aarav@example.com",
                "phone": "+919876543210",
                "company": "Acme Tech",
                "message": "Need CRM automation.",
                "submitted_at": "2026-12-01T09:00:00Z",
            },
            {
                "submission_id": " DUP-W1 ",
                "name": "  Aarav Mehta  ",
                "email": "AARAV@EXAMPLE.COM",
                "phone": "+91 98765-43210",
                "company": "Acme Tech",
                "message": "  Need CRM automation. ",
                "submitted_at": "2026-12-01T14:30:00+05:30",
            },
            {
                "submission_id": "DUP-W1",
                "name": "Aarav Mehta",
                "email": "aarav@example.com",
                "phone": "+919876543210",
                "company": "Acme Tech",
                "message": "Modified web message",
                "submitted_at": "2026-12-01T09:00:00Z",
            },
            "Need CRM automation.",
        ),
        (
            "email",
            {
                "message_id": "DUP-E1",
                "from_email": "aarav@example.com",
                "from_name": "Aarav Mehta",
                "subject": "CRM Enquiry",
                "body": "Can you share discovery details?",
                "received_at": "2026-12-01T09:00:00Z",
            },
            {
                "message_id": " DUP-E1 ",
                "from_email": "  AARAV@Example.COM ",
                "from_name": "Aarav Mehta",
                "subject": "  CRM Enquiry ",
                "body": "  Can you share discovery details?  ",
                "received_at": "2026-12-01T14:30:00+05:30",
            },
            {
                "message_id": "DUP-E1",
                "from_email": "aarav@example.com",
                "from_name": "Aarav Mehta",
                "subject": "CRM Enquiry",
                "body": "Tampered email body",
                "received_at": "2026-12-01T09:00:00Z",
            },
            "CRM Enquiry\n\nCan you share discovery details?",
        ),
        (
            "whatsapp",
            {
                "message_id": "DUP-M1",
                "sender_phone": "+12025550101",
                "profile_name": "Demo WA",
                "text": "Need follow-up workflow",
                "timestamp": "2026-12-01T09:00:00Z",
            },
            {
                "message_id": " DUP-M1 ",
                "sender_phone": "+1 (202) 555-0101",
                "profile_name": " Demo WA ",
                "text": "  Need follow-up workflow ",
                "timestamp": "2026-12-01T14:30:00+05:30",
            },
            {
                "message_id": "DUP-M1",
                "sender_phone": "+12025550101",
                "profile_name": "Demo WA",
                "text": "Tampered WA text",
                "timestamp": "2026-12-01T09:00:00Z",
            },
            "Need follow-up workflow",
        ),
        (
            "csv",
            {
                "row_id": "DUP-C1",
                "name": "Demo CSV",
                "email": "csvuser@example.com",
                "phone": "+12025550102",
                "company": "Northstar",
                "enquiry": "Need podcast editing",
                "created_at": "2026-12-01T09:00:00Z",
            },
            {
                "row_id": " DUP-C1 ",
                "name": "Demo CSV",
                "email": "CSVUSER@EXAMPLE.COM",
                "phone": "+1 202-555-0102",
                "company": " Northstar ",
                "enquiry": "  Need podcast editing ",
                "created_at": "2026-12-01T14:30:00+05:30",
            },
            {
                "row_id": "DUP-C1",
                "name": "Demo CSV",
                "email": "csvuser@example.com",
                "phone": "+12025550102",
                "company": "Northstar",
                "enquiry": "Tampered CSV enquiry",
                "created_at": "2026-12-01T09:00:00Z",
            },
            "Need podcast editing",
        ),
    ],
)
def test_duplicate_replay_and_payload_conflict_across_all_channels(
    multichannel_client: TestClient,
    sqlite_multichannel_session: Session,
    channel: str,
    initial_payload: dict[str, Any],
    canonical_replay_payload: dict[str, Any],
    mutated_payload: dict[str, Any],
    expected_msg: str,
) -> None:
    first = multichannel_client.post(f"/api/v1/ingest/{channel}", json=initial_payload)
    assert first.status_code == 201
    first_data = first.json()
    assert first_data["duplicate"] is False

    exact_replay = multichannel_client.post(f"/api/v1/ingest/{channel}", json=initial_payload)
    assert exact_replay.status_code == 200
    assert exact_replay.json()["duplicate"] is True
    assert exact_replay.json()["event_id"] == first_data["event_id"]
    assert exact_replay.json()["lead_id"] == first_data["lead_id"]

    canonical_replay = multichannel_client.post(
        f"/api/v1/ingest/{channel}", json=canonical_replay_payload
    )
    assert canonical_replay.status_code == 200
    assert canonical_replay.json()["duplicate"] is True
    assert canonical_replay.json()["event_id"] == first_data["event_id"]

    conflict = multichannel_client.post(f"/api/v1/ingest/{channel}", json=mutated_payload)
    assert conflict.status_code == 409
    assert conflict.json()["detail"]["code"] == "EVENT_PAYLOAD_CONFLICT"

    stored = sqlite_multichannel_session.get(Event, UUID(first_data["event_id"]))
    assert stored is not None
    assert stored.message == expected_msg
    assert stored.raw_payload == initial_payload


@pytest.mark.parametrize(
    ("channel", "malformed_payload"),
    [
        # Web malformed cases
        ("web", {"submission_id": "MW1", "email": "bad-email", "message": "Hi", "submitted_at": "2026-12-01T09:00:00Z"}),
        ("web", {"submission_id": "MW2", "phone": "9876543210", "message": "Hi", "submitted_at": "2026-12-01T09:00:00Z"}),
        ("web", {"submission_id": "MW3", "message": "   ", "submitted_at": "2026-12-01T09:00:00Z"}),
        ("web", {"submission_id": "MW4", "message": "Hi", "submitted_at": "2026-12-01T09:00:00"}),
        ("web", {"submission_id": "MW5", "message": "Hi", "submitted_at": "2026-12-01T09:00:00Z", "extra": 1}),
        # Email malformed cases
        ("email", {"message_id": "ME1", "from_email": "not-an-email", "body": "Hi", "received_at": "2026-12-01T09:00:00Z"}),
        ("email", {"message_id": "ME2", "from_email": "ok@example.com", "subject": "Enquiry", "body": "   ", "received_at": "2026-12-01T09:00:00Z"}),
        ("email", {"message_id": "ME3", "from_email": "ok@example.com", "subject": "S" * 501, "body": "Hi", "received_at": "2026-12-01T09:00:00Z"}),
        ("email", {"message_id": "ME4", "from_email": "ok@example.com", "body": "Hi", "received_at": "not-a-date"}),
        ("email", {"message_id": "ME5", "from_email": "ok@example.com", "body": "Hi", "received_at": "2026-12-01T09:00:00Z", "extra": "x"}),
        # WhatsApp malformed cases
        ("whatsapp", {"message_id": "MM1", "sender_phone": "12345", "text": "Hi", "timestamp": "2026-12-01T09:00:00Z"}),
        ("whatsapp", {"message_id": "MM2", "sender_phone": "+12025550101", "text": "   ", "timestamp": "2026-12-01T09:00:00Z"}),
        ("whatsapp", {"message_id": "MM3", "sender_phone": "+12025550101", "text": "x" * 8001, "timestamp": "2026-12-01T09:00:00Z"}),
        ("whatsapp", {"message_id": "MM4", "sender_phone": "+12025550101", "text": "Hi", "timestamp": "2026-12-01T09:00:00"}),
        ("whatsapp", {"message_id": "MM5", "sender_phone": "+12025550101", "text": "Hi", "timestamp": "2026-12-01T09:00:00Z", "extra": "x"}),
        # CSV row malformed cases
        ("csv", {"row_id": "MC1", "email": "bad", "enquiry": "Hi", "created_at": "2026-12-01T09:00:00Z"}),
        ("csv", {"row_id": "MC2", "phone": "+012345678", "enquiry": "Hi", "created_at": "2026-12-01T09:00:00Z"}),
        ("csv", {"row_id": "MC3", "enquiry": "   ", "created_at": "2026-12-01T09:00:00Z"}),
        ("csv", {"row_id": "MC4", "enquiry": "Hi", "created_at": "2026-12-01"}),
        ("csv", {"row_id": "MC5", "enquiry": "Hi", "created_at": "2026-12-01T09:00:00Z", "extra": "x"}),
        # Unsupported channel
        ("sms", {"message_id": "S1", "message": "Hello"}),
    ],
)
def test_malformed_messages_return_422_without_db_writes_across_channels(
    multichannel_client: TestClient,
    sqlite_multichannel_session: Session,
    channel: str,
    malformed_payload: dict[str, Any],
) -> None:
    leads_before = sqlite_multichannel_session.scalar(select(func.count()).select_from(Lead))
    events_before = sqlite_multichannel_session.scalar(select(func.count()).select_from(Event))

    resp = multichannel_client.post(f"/api/v1/ingest/{channel}", json=malformed_payload)
    assert resp.status_code == 422

    assert sqlite_multichannel_session.scalar(select(func.count()).select_from(Lead)) == leads_before
    assert sqlite_multichannel_session.scalar(select(func.count()).select_from(Event)) == events_before


def test_cross_channel_linking_and_multipart_csv_import_row_by_row(
    multichannel_client: TestClient,
    sqlite_multichannel_session: Session,
) -> None:
    # Seed Lead A via email (no phone yet) and Lead B via WhatsApp (no email yet)
    email_resp = multichannel_client.post(
        "/api/v1/ingest/email",
        json={
            "message_id": "E-X1",
            "from_email": "leadA@example.com",
            "from_name": "Lead A",
            "subject": "CRM",
            "body": "Looking for CRM automation.",
            "received_at": "2026-12-01T09:00:00Z",
        },
    )
    assert email_resp.status_code == 201
    lead_a_id = email_resp.json()["lead_id"]

    wa_resp = multichannel_client.post(
        "/api/v1/ingest/whatsapp",
        json={
            "message_id": "M-X1",
            "sender_phone": "+12025550222",
            "profile_name": "Lead B",
            "text": "Need coworking seats.",
            "timestamp": "2026-12-01T09:05:00Z",
        },
    )
    assert wa_resp.status_code == 201
    lead_b_id = wa_resp.json()["lead_id"]
    assert lead_a_id != lead_b_id

    # Seed one single-row CSV event directly via /ingest/csv to test cross-endpoint idempotency
    direct_csv = multichannel_client.post(
        "/api/v1/ingest/csv",
        json={
            "row_id": "CSV-PRIOR-1",
            "name": "Lead A",
            "email": "leada@example.com",
            "phone": "+12025550111",
            "company": "Alpha Corp",
            "enquiry": "Initial CSV row",
            "created_at": "2026-12-01T09:10:00Z",
        },
    )
    assert direct_csv.status_code == 201
    assert direct_csv.json()["lead_id"] == lead_a_id

    # Multipart CSV import containing:
    # 1. Exact duplicate of CSV-PRIOR-1 -> 200 duplicate (linked to Lead A)
    # 2. Mutated payload with same CSV-PRIOR-1 -> 409 conflict
    # 3. New row matching Lead B by phone -> 201 created (linked to Lead B)
    # 4. New row mixing Lead A email + Lead B phone -> 201 created with identity_conflict=True, lead_id=None
    # 5. Malformed row (bad email) -> 422 error
    # 6. Ragged row (wrong column count) -> 422 error
    # 7. New row with missing contact -> 201 created with missing_contact=True
    csv_content = (
        "row_id,name,email,phone,company,enquiry,created_at\n"
        "CSV-PRIOR-1,Lead A,LEADA@example.com,+1 202-555-0111,Alpha Corp,Initial CSV row,2026-12-01T09:10:00Z\n"
        "CSV-PRIOR-1,Lead A,leada@example.com,+12025550111,Alpha Corp,Tampered row,2026-12-01T09:10:00Z\n"
        "CSV-NEW-2,Lead B,leadb@example.com,+12025550222,Beta LLC,Follow-up via CSV,2026-12-01T09:15:00Z\n"
        "CSV-CONF-3,Ambiguous,leada@example.com,+12025550222,,Mixed identities,2026-12-01T09:20:00Z\n"
        "CSV-BAD-4,Bad Email,not-an-email,,,Should fail validation,2026-12-01T09:25:00Z\n"
        "CSV-RAG-5,Only,Three\n"
        "CSV-NOCONTACT-6,No Contact,,,Gamma Co,Need website,2026-12-01T09:30:00Z\n"
    ).encode("utf-8")

    import_resp = multichannel_client.post(
        "/api/v1/imports/csv",
        files={"file": ("batch.csv", csv_content, "text/csv")},
    )
    assert import_resp.status_code == 200, import_resp.text
    summary = import_resp.json()
    assert summary["filename"] == "batch.csv"
    assert summary["total_rows"] == 7
    assert summary["created_count"] == 3
    assert summary["duplicate_count"] == 1
    assert summary["conflict_count"] == 1
    assert summary["error_count"] == 2

    rows = summary["results"]
    assert rows[0]["status"] == 200
    assert rows[0]["outcome"] == "duplicate"
    assert rows[0]["lead_id"] == lead_a_id

    assert rows[1]["status"] == 409
    assert rows[1]["outcome"] == "conflict"
    assert rows[1]["error_code"] == "EVENT_PAYLOAD_CONFLICT"

    assert rows[2]["status"] == 201
    assert rows[2]["outcome"] == "created"
    assert rows[2]["lead_id"] == lead_b_id

    assert rows[3]["status"] == 201
    assert rows[3]["outcome"] == "created"
    assert rows[3]["identity_conflict"] is True
    assert rows[3]["lead_id"] is None

    assert rows[4]["status"] == 422
    assert rows[4]["outcome"] == "error"
    assert rows[4]["error_code"] == "VALIDATION_ERROR"

    assert rows[5]["status"] == 422
    assert rows[5]["outcome"] == "error"
    assert rows[5]["error_code"] == "MALFORMED_CSV_ROW"

    assert rows[6]["status"] == 201
    assert rows[6]["outcome"] == "created"
    assert rows[6]["missing_contact"] is True
    assert rows[6]["lead_id"] is not None

    # Verify Lead A's original CSV-PRIOR-1 event was not overwritten by conflict row 2
    prior_event = sqlite_multichannel_session.scalars(
        select(Event).where(Event.channel == "csv", Event.external_id == "CSV-PRIOR-1")
    ).one()
    assert prior_event.message == "Initial CSV row"

    # Verify Lead B was backfilled with email from CSV-NEW-2
    lead_b_detail = multichannel_client.get(f"/api/v1/leads/{lead_b_id}").json()
    assert lead_b_detail["email"] == "leadb@example.com"
    assert lead_b_detail["phone"] == "+12025550222"
    assert len(lead_b_detail["events"]) == 2


@pytest.mark.parametrize(
    ("filename", "raw_bytes", "content_type", "expected_code"),
    [
        ("bad.txt", b"row_id,enquiry,created_at\nC1,Hi,2026-12-01T09:00:00Z\n", "text/plain", "UNSUPPORTED_FILE_TYPE"),
        ("bad.csv", b"row_id,enquiry,created_at\nC1,Hi,2026-12-01T09:00:00Z\n", "application/pdf", "UNSUPPORTED_FILE_TYPE"),
        ("empty.csv", b"", "text/csv", "EMPTY_CSV_FILE"),
        ("headers_only.csv", b"row_id,enquiry,created_at\n", "text/csv", "EMPTY_CSV_FILE"),
        ("bad_utf8.csv", b"\xff\xfe", "text/csv", "INVALID_CSV_ENCODING"),
        ("missing_col.csv", b"row_id,email\nC1,a@example.com\n", "text/csv", "INVALID_CSV_HEADERS"),
        ("unknown_col.csv", b"row_id,enquiry,created_at,foo\nC1,Hi,2026-12-01T09:00:00Z,bar\n", "text/csv", "INVALID_CSV_HEADERS"),
    ],
)
def test_csv_import_rejects_invalid_files_with_422_and_no_db_writes(
    multichannel_client: TestClient,
    sqlite_multichannel_session: Session,
    filename: str,
    raw_bytes: bytes,
    content_type: str,
    expected_code: str,
) -> None:
    events_before = sqlite_multichannel_session.scalar(select(func.count()).select_from(Event))

    resp = multichannel_client.post(
        "/api/v1/imports/csv",
        files={"file": (filename, raw_bytes, content_type)},
    )
    assert resp.status_code == 422
    assert resp.json()["detail"]["code"] == expected_code
    assert sqlite_multichannel_session.scalar(select(func.count()).select_from(Event)) == events_before


def test_csv_import_rejects_invalid_actor_role_with_403(
    multichannel_client: TestClient,
) -> None:
    resp = multichannel_client.post(
        "/api/v1/imports/csv",
        headers={"X-User-Role": "guest"},
        files={
            "file": (
                "ok.csv",
                b"row_id,enquiry,created_at\nC1,Hi,2026-12-01T09:00:00Z\n",
                "text/csv",
            )
        },
    )
    assert resp.status_code == 403
    assert resp.json()["detail"]["code"] == "INSUFFICIENT_ROLE"
