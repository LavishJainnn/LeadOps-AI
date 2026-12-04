import json
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient
import pytest
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.models.event import Event
from app.models.lead import Lead

DATASET_PATH = Path(__file__).resolve().parents[2] / "test datasets" / "channel_cases.jsonl"


def test_ingest_web_route_in_openapi(client: TestClient) -> None:
    openapi = client.get("/openapi.json").json()
    assert "/api/v1/ingest/web" in openapi["paths"]
    assert "/api/v1/ingest/{channel}" in openapi["paths"]


def test_web_form_ingestion_stores_raw_and_normalized_data(
    client: TestClient, db_session: Session
) -> None:
    raw_body = {
        "submission_id": "WEB-100",
        "name": "  Priya Nair  ",
        "email": "  PRIYA.NAIR@Example.COM ",
        "phone": " +91 98765-43210 ",
        "company": "  Northstar Labs  ",
        "message": "  Looking for CRM automation for our sales team.  ",
        "submitted_at": "2026-12-01T14:30:00+05:30",
    }

    resp = client.post("/api/v1/ingest/web", json=raw_body)
    assert resp.status_code == 201
    data = resp.json()
    assert data["channel"] == "web"
    assert data["external_id"] == "WEB-100"
    assert data["duplicate"] is False
    assert data["identity_conflict"] is False
    assert data["missing_contact"] is False
    assert data["lead_id"] is not None
    assert data["occurred_at"].startswith("2026-12-01T09:00:00")

    stored_event = db_session.scalars(
        select(Event).where(Event.channel == "web", Event.external_id == "WEB-100")
    ).one()
    assert stored_event.raw_payload == raw_body
    assert stored_event.message == "Looking for CRM automation for our sales team."
    assert stored_event.subject is None

    lead_resp = client.get(f"/api/v1/leads/{data['lead_id']}")
    assert lead_resp.status_code == 200
    lead_data = lead_resp.json()
    assert lead_data["name"] == "Priya Nair"
    assert lead_data["email"] == "priya.nair@example.com"
    assert lead_data["phone"] == "+919876543210"
    assert lead_data["company"] == "Northstar Labs"
    assert lead_data["missing_contact"] is False
    assert len(lead_data["events"]) == 1
    assert "raw_payload" not in lead_data["events"][0]


def test_incomplete_submissions_missing_contact_vs_missing_required(
    client: TestClient, db_session: Session
) -> None:
    # Missing optional contact fields (email and phone both absent/null) is allowed and flagged.
    first_incomplete = client.post(
        "/api/v1/ingest/web",
        json={
            "submission_id": "WEB-NOCONTACT-1",
            "name": "Same Name",
            "email": None,
            "phone": None,
            "company": "Same Company",
            "message": "Interested in workspace options.",
            "submitted_at": "2026-12-01T09:00:00Z",
        },
    )
    assert first_incomplete.status_code == 201
    first_data = first_incomplete.json()
    assert first_data["missing_contact"] is True
    assert first_data["identity_conflict"] is False
    assert first_data["lead_id"] is not None

    # A second missing-contact submission with identical name/company must NOT fuzzy-merge.
    second_incomplete = client.post(
        "/api/v1/ingest/web",
        json={
            "submission_id": "WEB-NOCONTACT-2",
            "name": "Same Name",
            "company": "Same Company",
            "message": "Another enquiry without contact info.",
            "submitted_at": "2026-12-01T09:05:00Z",
        },
    )
    assert second_incomplete.status_code == 201
    second_data = second_incomplete.json()
    assert second_data["missing_contact"] is True
    assert second_data["lead_id"] != first_data["lead_id"]

    # Missing required fields must return 422 without persisting anything.
    events_before = db_session.scalar(select(func.count()).select_from(Event))
    missing_message = client.post(
        "/api/v1/ingest/web",
        json={
            "submission_id": "WEB-MISSING-MSG",
            "email": "test@example.com",
            "submitted_at": "2026-12-01T09:00:00Z",
        },
    )
    assert missing_message.status_code == 422
    missing_id = client.post(
        "/api/v1/ingest/web",
        json={
            "email": "test@example.com",
            "message": "Hello",
            "submitted_at": "2026-12-01T09:00:00Z",
        },
    )
    assert missing_id.status_code == 422
    assert db_session.scalar(select(func.count()).select_from(Event)) == events_before


@pytest.mark.parametrize(
    ("channel", "payload"),
    [
        (
            "web",
            {
                "submission_id": "INV-1",
                "email": "not-an-email",
                "message": "Need CRM",
                "submitted_at": "2026-12-01T09:00:00Z",
            },
        ),
        (
            "web",
            {
                "submission_id": "INV-2",
                "phone": "9876543210",
                "message": "Need CRM",
                "submitted_at": "2026-12-01T09:00:00Z",
            },
        ),
        (
            "web",
            {
                "submission_id": "INV-3",
                "email": "valid@example.com",
                "message": "   ",
                "submitted_at": "2026-12-01T09:00:00Z",
            },
        ),
        (
            "web",
            {
                "submission_id": "INV-4",
                "email": "valid@example.com",
                "message": "Need CRM",
                "submitted_at": "2026-12-01T09:00:00",  # naive datetime rejected
            },
        ),
        (
            "web",
            {
                "submission_id": "INV-5",
                "email": "valid@example.com",
                "message": "x" * 8001,
                "submitted_at": "2026-12-01T09:00:00Z",
            },
        ),
        (
            "web",
            {
                "submission_id": "INV-6",
                "email": "valid@example.com",
                "message": "Need CRM",
                "submitted_at": "2026-12-01T09:00:00Z",
                "unexpected_key": "rejected",
            },
        ),
        (
            "sms",
            {
                "message_id": "S1",
                "message": "Unsupported channel",
            },
        ),
    ],
)
def test_invalid_submissions_return_422_without_db_writes(
    client: TestClient, db_session: Session, channel: str, payload: dict[str, Any]
) -> None:
    leads_before = db_session.scalar(select(func.count()).select_from(Lead))
    events_before = db_session.scalar(select(func.count()).select_from(Event))

    resp = client.post(f"/api/v1/ingest/{channel}", json=payload)
    assert resp.status_code == 422

    assert db_session.scalar(select(func.count()).select_from(Lead)) == leads_before
    assert db_session.scalar(select(func.count()).select_from(Event)) == events_before


def test_idempotent_replay_and_payload_conflict(
    client: TestClient, db_session: Session
) -> None:
    initial_payload = {
        "submission_id": "WEB-IDEMP-1",
        "name": "Riya Sen",
        "email": "riya@example.com",
        "phone": "+919800011122",
        "company": "Sen Studio",
        "message": "Need media planning.",
        "submitted_at": "2026-12-01T09:00:00Z",
    }

    first = client.post("/api/v1/ingest/web", json=initial_payload)
    assert first.status_code == 201
    first_data = first.json()

    # Exact replay -> 200 duplicate=True, same event_id & lead_id
    exact_replay = client.post("/api/v1/ingest/web", json=initial_payload)
    assert exact_replay.status_code == 200
    exact_data = exact_replay.json()
    assert exact_data["duplicate"] is True
    assert exact_data["event_id"] == first_data["event_id"]
    assert exact_data["lead_id"] == first_data["lead_id"]

    # Equivalent canonical replay (email case, whitespace, timezone offset) -> 200 duplicate=True
    canonical_replay = client.post(
        "/api/v1/ingest/web",
        json={
            "submission_id": " WEB-IDEMP-1 ",
            "name": "  Riya Sen ",
            "email": "RIYA@EXAMPLE.COM",
            "phone": "+91 98000-11122",
            "company": "Sen Studio",
            "message": "  Need media planning. ",
            "submitted_at": "2026-12-01T14:30:00+05:30",
        },
    )
    assert canonical_replay.status_code == 200
    assert canonical_replay.json()["duplicate"] is True
    assert canonical_replay.json()["event_id"] == first_data["event_id"]

    # Mutated payload with same submission_id -> 409 and no overwrite
    conflict = client.post(
        "/api/v1/ingest/web",
        json={**initial_payload, "message": "Tampered message"},
    )
    assert conflict.status_code == 409
    assert conflict.json()["detail"]["code"] == "EVENT_PAYLOAD_CONFLICT"

    stored = db_session.get(Event, first_data["event_id"])
    assert stored is not None
    assert stored.message == "Need media planning."


def test_conservative_dedup_reopens_approved_lead_and_flags_conflicts(
    client: TestClient, db_session: Session
) -> None:
    # Create Lead A via web
    lead_a_resp = client.post(
        "/api/v1/ingest/web",
        json={
            "submission_id": "W-A1",
            "name": "Lead A",
            "email": "leada@example.com",
            "phone": "+12025550111",
            "message": "Initial web enquiry",
            "submitted_at": "2026-12-01T09:00:00Z",
        },
    )
    assert lead_a_resp.status_code == 201
    lead_a_id = lead_a_resp.json()["lead_id"]

    # Mark Lead A approved
    patch_resp = client.patch(f"/api/v1/leads/{lead_a_id}", json={"status": "approved"})
    assert patch_resp.status_code == 200
    assert patch_resp.json()["status"] == "approved"

    # Follow-up email for Lead A moves status back to review
    follow_up = client.post(
        "/api/v1/ingest/email",
        json={
            "message_id": "E-A1",
            "from_email": "LEADA@example.com",
            "from_name": "Lead A",
            "subject": "Follow up",
            "body": "Checking timelines",
            "received_at": "2026-12-01T10:00:00Z",
        },
    )
    assert follow_up.status_code == 201
    assert follow_up.json()["lead_id"] == lead_a_id
    assert client.get(f"/api/v1/leads/{lead_a_id}").json()["status"] == "review"

    # Create Lead B with distinct phone
    lead_b_resp = client.post(
        "/api/v1/ingest/whatsapp",
        json={
            "message_id": "M-B1",
            "sender_phone": "+12025550222",
            "profile_name": "Lead B",
            "text": "Workspace question",
            "timestamp": "2026-12-01T10:30:00Z",
        },
    )
    assert lead_b_resp.status_code == 201
    assert lead_b_resp.json()["lead_id"] != lead_a_id

    # Submission mixing Lead A's email and Lead B's phone -> unlinked identity_conflict=True
    conflict_event = client.post(
        "/api/v1/ingest/web",
        json={
            "submission_id": "W-CONFLICT",
            "name": "Ambiguous",
            "email": "leada@example.com",
            "phone": "+12025550222",
            "message": "Mixed identity",
            "submitted_at": "2026-12-01T11:00:00Z",
        },
    )
    assert conflict_event.status_code == 201
    conflict_data = conflict_event.json()
    assert conflict_data["lead_id"] is None
    assert conflict_data["identity_conflict"] is True
    assert conflict_data["duplicate"] is False

    stored_conflict = db_session.get(Event, conflict_data["event_id"])
    assert stored_conflict is not None
    assert stored_conflict.lead_id is None
    assert stored_conflict.identity_conflict is True


def test_replay_channel_cases_fixture_suite(client: TestClient) -> None:
    """Replay all 16 ordered fixtures in test datasets/channel_cases.jsonl."""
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

        resp = client.post(f"/api/v1/ingest/{channel}", json=payload)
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
