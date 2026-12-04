from datetime import datetime, timezone

import pytest
from pydantic import ValidationError

from app.adapters import normalize_channel_payload
from app.schemas.ingest import NormalizedEvent


def test_normalized_event_strips_and_normalizes_all_fields() -> None:
    event = NormalizedEvent(
        channel="web",
        external_id="  W001  ",
        occurred_at="2026-12-01T14:30:00+05:30",  # type: ignore[arg-type]
        name="  Demo Contact  ",
        email="  DEMO1@Example.COM ",  # type: ignore[arg-type]
        phone=" +1 (202) 555-0101 ",
        company="  Demo Co ",
        message="  Need CRM automation  ",
        subject="   ",
    )

    assert event.external_id == "W001"
    assert event.occurred_at == datetime(2026, 12, 1, 9, 0, tzinfo=timezone.utc)
    assert event.name == "Demo Contact"
    assert str(event.email) == "demo1@example.com"
    assert event.phone == "+12025550101"
    assert event.company == "Demo Co"
    assert event.message == "Need CRM automation"
    assert event.subject is None
    assert event.missing_contact is False


def test_normalized_event_flags_missing_contact() -> None:
    event = NormalizedEvent(
        channel="web",
        external_id="W004",
        occurred_at="2026-12-01T09:00:00Z",  # type: ignore[arg-type]
        name="Demo",
        email="",  # type: ignore[arg-type]
        phone="   ",
        company=None,
        message="Need a website",
        subject=None,
    )
    assert event.email is None
    assert event.phone is None
    assert event.missing_contact is True


@pytest.mark.parametrize(
    "bad_timestamp",
    [
        "not-a-date",
        "",
        "   ",
        "2026-12-01",
        "2026-12-01T09:00:00",  # naive timestamp without timezone
        1733043600,
    ],
)
def test_normalized_event_rejects_invalid_or_naive_timestamps(bad_timestamp: object) -> None:
    with pytest.raises(ValidationError):
        NormalizedEvent(
            channel="web",
            external_id="W005",
            occurred_at=bad_timestamp,  # type: ignore[arg-type]
            message="Need CRM",
        )


@pytest.mark.parametrize("bad_phone", ["123", "9876543210", "+0123456789", "+1202abc0101", "+1234567890123456"])
def test_normalized_event_rejects_invalid_e164_phone(bad_phone: str) -> None:
    with pytest.raises(ValidationError):
        NormalizedEvent(
            channel="whatsapp",
            external_id="M002",
            occurred_at="2026-12-01T09:00:00Z",  # type: ignore[arg-type]
            phone=bad_phone,
            message="Need help",
        )


def test_normalized_event_forbids_unexpected_fields_and_oversized_message() -> None:
    with pytest.raises(ValidationError):
        NormalizedEvent(
            channel="web",
            external_id="W001",
            occurred_at="2026-12-01T09:00:00Z",  # type: ignore[arg-type]
            message="Hello",
            unexpected="bad",  # type: ignore[call-arg]
        )

    with pytest.raises(ValidationError):
        NormalizedEvent(
            channel="web",
            external_id="W007",
            occurred_at="2026-12-01T09:00:00Z",  # type: ignore[arg-type]
            message="x" * 8001,
        )


def test_email_adapter_validates_nonblank_body_before_subject() -> None:
    with pytest.raises(ValidationError):
        normalize_channel_payload(
            "email",
            {
                "message_id": "E002",
                "from_email": "demo3@example.com",
                "from_name": "Demo Contact",
                "subject": "Enquiry",
                "body": "   ",
                "received_at": "2026-12-01T09:00:00Z",
            },
        )

    normalized = normalize_channel_payload(
        "email",
        {
            "message_id": "E001",
            "from_email": "DEMO1@example.com",
            "from_name": "Demo Contact",
            "subject": "  Enquiry  ",
            "body": "  Can you explain CRM integration? ",
            "received_at": "2026-12-01T09:00:00Z",
        },
    )
    assert normalized.subject == "Enquiry"
    assert normalized.message == "Enquiry\n\nCan you explain CRM integration?"
    assert str(normalized.email) == "demo1@example.com"


def test_canonical_payload_hash_consistency_and_sensitivity() -> None:
    e1 = normalize_channel_payload(
        "web",
        {
            "submission_id": "W001",
            "name": "Demo Contact",
            "email": "demo1@example.com",
            "phone": "+12025550101",
            "company": "Fictional Demo Co",
            "message": "Need CRM automation",
            "submitted_at": "2026-12-01T09:00:00Z",
        },
    )
    e2 = normalize_channel_payload(
        "web",
        {
            "submission_id": " W001 ",
            "name": "  Demo Contact ",
            "email": "DEMO1@EXAMPLE.COM",
            "phone": "+1 202-555-0101",
            "company": "Fictional Demo Co",
            "message": "  Need CRM automation  ",
            "submitted_at": "2026-12-01T14:30:00+05:30",
        },
    )
    e3 = normalize_channel_payload(
        "web",
        {
            "submission_id": "W001",
            "name": "Demo Contact",
            "email": "demo1@example.com",
            "phone": "+12025550101",
            "company": "Fictional Demo Co",
            "message": "Changed message",
            "submitted_at": "2026-12-01T09:00:00Z",
        },
    )

    assert e1.compute_payload_hash() == e2.compute_payload_hash()
    assert e1.compute_payload_hash() != e3.compute_payload_hash()
