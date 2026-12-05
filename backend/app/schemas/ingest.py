from datetime import datetime, timezone
import hashlib
import json
from typing import Any, Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, EmailStr, Field, field_validator

from app.normalization import (
    clean_optional_str,
    clean_required_str,
    normalize_e164_phone,
    normalize_email_str,
    normalize_utc_datetime,
)
from app.schemas.lead import ChannelType


class NormalizedEvent(BaseModel):
    """Canonical normalized inbound enquiry contract across all channels."""

    model_config = ConfigDict(extra="forbid")

    channel: ChannelType
    external_id: str = Field(min_length=1, max_length=128)
    occurred_at: datetime
    name: str | None = Field(default=None, max_length=255)
    email: EmailStr | None = Field(default=None, max_length=320)
    phone: str | None = Field(default=None, max_length=32)
    company: str | None = Field(default=None, max_length=255)
    message: str = Field(min_length=1, max_length=8000)
    subject: str | None = Field(default=None, max_length=500)

    @field_validator("external_id", "message", mode="before")
    @classmethod
    def trim_required_strings(cls, value: Any) -> Any:
        return clean_required_str(value)

    @field_validator("name", "company", "subject", mode="before")
    @classmethod
    def trim_optional_strings(cls, value: Any) -> Any:
        return clean_optional_str(value)

    @field_validator("email", mode="before")
    @classmethod
    def normalize_email(cls, value: Any) -> Any:
        return normalize_email_str(value)

    @field_validator("phone", mode="before")
    @classmethod
    def normalize_phone(cls, value: Any) -> Any:
        return normalize_e164_phone(value)

    @field_validator("occurred_at", mode="before")
    @classmethod
    def normalize_occurred_at(cls, value: Any) -> datetime:
        return normalize_utc_datetime(value)

    @property
    def missing_contact(self) -> bool:
        """True when neither email nor phone is present after normalization."""
        return self.email is None and self.phone is None

    def canonical_payload_dict(self) -> dict[str, Any]:
        """Return a deterministic JSON-serializable representation for hashing."""
        utc_ts = (
            self.occurred_at.astimezone(timezone.utc)
            .isoformat()
            .replace("+00:00", "Z")
        )
        return {
            "channel": self.channel,
            "external_id": self.external_id,
            "occurred_at": utc_ts,
            "name": self.name,
            "email": str(self.email) if self.email is not None else None,
            "phone": self.phone,
            "company": self.company,
            "message": self.message,
            "subject": self.subject,
        }

    def compute_payload_hash(self) -> str:
        """Compute deterministic SHA-256 hex digest of the canonical event payload."""
        encoded = json.dumps(
            self.canonical_payload_dict(),
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
        ).encode("utf-8")
        return hashlib.sha256(encoded).hexdigest()


class WebIngestPayload(BaseModel):
    """Raw incoming payload contract for web-form submissions (preserves raw strings)."""

    model_config = ConfigDict(extra="forbid")

    submission_id: str
    name: str | None = None
    email: str | None = None
    phone: str | None = None
    company: str | None = None
    message: str
    submitted_at: str


class EmailIngestPayload(BaseModel):
    """Raw incoming payload contract for email channel fixtures."""

    model_config = ConfigDict(extra="forbid")

    message_id: str
    from_email: str | None = None
    from_name: str | None = None
    subject: str | None = None
    body: str
    received_at: str

    @field_validator("body")
    @classmethod
    def require_nonblank_body(cls, value: str) -> str:
        """Validate nonblank email body before prepending subject."""
        if not value.strip():
            raise ValueError("Email body must not be blank")
        return value


class WhatsAppIngestPayload(BaseModel):
    """Raw incoming payload contract for WhatsApp channel fixtures."""

    model_config = ConfigDict(extra="forbid")

    message_id: str
    sender_phone: str | None = None
    profile_name: str | None = None
    text: str
    timestamp: str


class CsvIngestPayload(BaseModel):
    """Raw incoming payload contract for CSV row fixtures."""

    model_config = ConfigDict(extra="forbid")

    row_id: str
    name: str | None = None
    email: str | None = None
    phone: str | None = None
    company: str | None = None
    enquiry: str
    created_at: str


class IngestResponse(BaseModel):
    """API response returned after channel ingestion."""

    event_id: UUID
    lead_id: UUID | None
    channel: ChannelType
    external_id: str
    duplicate: bool
    identity_conflict: bool
    missing_contact: bool
    occurred_at: datetime


class CsvImportRowResult(BaseModel):
    """Per-row ingestion outcome returned by multipart CSV import."""

    row_number: int
    row_id: str | None = None
    status: int
    outcome: Literal["created", "duplicate", "conflict", "error"]
    event_id: UUID | None = None
    lead_id: UUID | None = None
    duplicate: bool = False
    identity_conflict: bool = False
    missing_contact: bool = False
    error_code: str | None = None
    error_message: str | None = None


class CsvImportResponse(BaseModel):
    """Summary and ordered per-row results for multipart CSV import."""

    filename: str
    total_rows: int
    created_count: int
    duplicate_count: int
    conflict_count: int
    error_count: int
    results: list[CsvImportRowResult]
