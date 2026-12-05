from datetime import datetime, timezone

import pytest
from pydantic import ValidationError

from app.adapters import (
    ChannelNormalizationService,
    CsvImportAdapter,
    normalize_channel_payload,
)
from app.exceptions import DomainError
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


def test_common_normalization_service_covers_all_channels_and_rejects_unknown() -> None:
    service = ChannelNormalizationService()

    email_ev = service.normalize(
        "email",
        {
            "message_id": " E-10 ",
            "from_email": "  USER@Example.COM ",
            "from_name": "  User Name ",
            "subject": "   ",
            "body": "  Need CRM workflow  ",
            "received_at": "2026-12-01T14:30:00+05:30",
        },
    )
    assert email_ev.channel == "email"
    assert email_ev.external_id == "E-10"
    assert str(email_ev.email) == "user@example.com"
    assert email_ev.subject is None
    assert email_ev.message == "Need CRM workflow"
    assert email_ev.occurred_at == datetime(2026, 12, 1, 9, 0, tzinfo=timezone.utc)

    wa_ev = service.normalize(
        "whatsapp",
        {
            "message_id": " M-10 ",
            "sender_phone": " +1 (202) 555-0199 ",
            "profile_name": "  WA User  ",
            "text": "  Interested in coworking  ",
            "timestamp": "2026-12-01T09:00:00Z",
        },
    )
    assert wa_ev.channel == "whatsapp"
    assert wa_ev.phone == "+12025550199"
    assert wa_ev.name == "WA User"
    assert wa_ev.message == "Interested in coworking"

    csv_ev = service.normalize(
        "csv",
        {
            "row_id": " C-10 ",
            "name": "",
            "email": "  CSV@Example.COM ",
            "phone": "",
            "company": "  Acme ",
            "enquiry": "  Need podcast editing ",
            "created_at": "2026-12-01T09:00:00Z",
        },
    )
    assert csv_ev.channel == "csv"
    assert csv_ev.external_id == "C-10"
    assert csv_ev.name is None
    assert str(csv_ev.email) == "csv@example.com"
    assert csv_ev.phone is None
    assert csv_ev.company == "Acme"
    assert csv_ev.message == "Need podcast editing"

    with pytest.raises(DomainError) as exc_info:
        service.normalize("sms", {"message": "hello"})  # type: ignore[arg-type]
    assert exc_info.value.status_code == 422
    assert exc_info.value.code == "UNSUPPORTED_CHANNEL"


@pytest.mark.parametrize(
    ("channel", "bad_payload"),
    [
        (
            "email",
            {
                "message_id": "E-BAD-1",
                "from_email": "bad-email",
                "body": "Valid body",
                "received_at": "2026-12-01T09:00:00Z",
            },
        ),
        (
            "email",
            {
                "message_id": "E-BAD-2",
                "from_email": "ok@example.com",
                "subject": "x" * 501,
                "body": "Valid body",
                "received_at": "2026-12-01T09:00:00Z",
            },
        ),
        (
            "email",
            {
                "message_id": "E-BAD-3",
                "from_email": "ok@example.com",
                "body": "Valid body",
                "received_at": "2026-12-01T09:00:00Z",
                "unexpected": True,
            },
        ),
        (
            "whatsapp",
            {
                "message_id": "M-BAD-1",
                "sender_phone": "+12025550101",
                "text": "   ",
                "timestamp": "2026-12-01T09:00:00Z",
            },
        ),
        (
            "whatsapp",
            {
                "message_id": "M-BAD-2",
                "sender_phone": "+12025550101",
                "text": "Hello",
                "timestamp": "2026-12-01T09:00:00",  # naive timestamp
            },
        ),
        (
            "whatsapp",
            {
                "message_id": "M-BAD-3",
                "sender_phone": "+12025550101",
                "text": "Hello",
                "timestamp": "2026-12-01T09:00:00Z",
                "extra": "nope",
            },
        ),
        (
            "csv",
            {
                "row_id": "C-BAD-1",
                "email": "ok@example.com",
                "enquiry": "   ",
                "created_at": "2026-12-01T09:00:00Z",
            },
        ),
        (
            "csv",
            {
                "row_id": "C-BAD-2",
                "phone": "9876543210",
                "enquiry": "Need CRM",
                "created_at": "2026-12-01T09:00:00Z",
            },
        ),
        (
            "csv",
            {
                "row_id": "C-BAD-3",
                "enquiry": "Need CRM",
                "created_at": "2026-12-01T09:00:00Z",
                "extra": "forbidden",
            },
        ),
    ],
)
def test_channel_adapters_reject_malformed_payloads(
    channel: str, bad_payload: dict[str, object]
) -> None:
    with pytest.raises(ValidationError):
        normalize_channel_payload(channel, bad_payload)  # type: ignore[arg-type]


def test_csv_import_adapter_parses_bom_and_flags_ragged_rows() -> None:
    adapter = CsvImportAdapter()
    csv_bytes = (
        "\ufeffrow_id,name,email,phone,company,enquiry,created_at\r\n"
        "C101,Asha,asha@example.com,+12025550111,Acme,Need CRM,2026-12-01T09:00:00Z\r\n"
        "C102,Only,Two\r\n"
    ).encode("utf-8")

    rows = adapter.parse_bytes(
        filename="leads.csv",
        raw_bytes=csv_bytes,
        content_type="text/csv; charset=utf-8",
    )
    assert len(rows) == 2
    assert rows[0].row_number == 1
    assert rows[0].row_id == "C101"
    assert rows[0].malformed_error is None
    assert rows[0].raw_payload["email"] == "asha@example.com"

    assert rows[1].row_number == 2
    assert rows[1].row_id == "C102"
    assert rows[1].malformed_error is not None


@pytest.mark.parametrize(
    ("filename", "raw_bytes", "content_type", "expected_code"),
    [
        ("", b"row_id,enquiry,created_at\nC1,Hi,2026-12-01T09:00:00Z\n", "text/csv", "INVALID_FILENAME"),
        ("leads.txt", b"row_id,enquiry,created_at\nC1,Hi,2026-12-01T09:00:00Z\n", "text/plain", "UNSUPPORTED_FILE_TYPE"),
        ("leads.csv", b"row_id,enquiry,created_at\nC1,Hi,2026-12-01T09:00:00Z\n", "application/pdf", "UNSUPPORTED_FILE_TYPE"),
        ("empty.csv", b"", "text/csv", "EMPTY_CSV_FILE"),
        ("header_only.csv", b"row_id,enquiry,created_at\n", "text/csv", "EMPTY_CSV_FILE"),
        ("bad_utf8.csv", b"\xff\xfe\xfd", "text/csv", "INVALID_CSV_ENCODING"),
        ("missing_cols.csv", b"row_id,email\nC1,a@example.com\n", "text/csv", "INVALID_CSV_HEADERS"),
        ("dup_cols.csv", b"row_id,row_id,enquiry,created_at\nC1,C1,Hi,2026-12-01T09:00:00Z\n", "text/csv", "INVALID_CSV_HEADERS"),
        ("extra_cols.csv", b"row_id,enquiry,created_at,hack\nC1,Hi,2026-12-01T09:00:00Z,x\n", "text/csv", "INVALID_CSV_HEADERS"),
    ],
)
def test_csv_import_adapter_rejects_invalid_files(
    filename: str,
    raw_bytes: bytes,
    content_type: str | None,
    expected_code: str,
) -> None:
    adapter = CsvImportAdapter()
    with pytest.raises(DomainError) as exc_info:
        adapter.parse_bytes(
            filename=filename,
            raw_bytes=raw_bytes,
            content_type=content_type,
        )
    assert exc_info.value.status_code == 422
    assert exc_info.value.code == expected_code


def test_csv_import_adapter_enforces_size_and_row_limits() -> None:
    adapter = CsvImportAdapter()
    with pytest.raises(DomainError) as size_exc:
        adapter.parse_bytes(
            filename="big.csv",
            raw_bytes=b"x" * 101,
            content_type="text/csv",
            max_bytes=100,
        )
    assert size_exc.value.status_code == 422
    assert size_exc.value.code == "CSV_TOO_LARGE"

    two_rows = (
        b"row_id,enquiry,created_at\n"
        b"C1,Need CRM,2026-12-01T09:00:00Z\n"
        b"C2,Need SEO,2026-12-01T09:01:00Z\n"
    )
    with pytest.raises(DomainError) as rows_exc:
        adapter.parse_bytes(
            filename="many.csv",
            raw_bytes=two_rows,
            content_type="text/csv",
            max_rows=1,
        )
    assert rows_exc.value.status_code == 422
    assert rows_exc.value.code == "CSV_TOO_MANY_ROWS"
