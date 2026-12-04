import re
from datetime import datetime
from typing import Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, EmailStr, Field, field_validator

LeadStatus = Literal["new", "review", "approved", "rejected"]
ChannelType = Literal["web", "email", "whatsapp", "csv"]

E164_PHONE_REGEX = re.compile(r"^\+[1-9]\d{7,14}$")


def _clean_optional_str(value: str | None) -> str | None:
    if value is None:
        return None
    stripped = value.strip()
    return stripped if stripped else None


class LeadBase(BaseModel):
    """Shared validated fields for Lead payloads."""

    model_config = ConfigDict(extra="forbid")

    name: str | None = Field(default=None, max_length=255)
    email: EmailStr | None = None
    phone: str | None = Field(default=None, max_length=32)
    company: str | None = Field(default=None, max_length=255)

    @field_validator("name", "company", mode="before")
    @classmethod
    def normalize_text(cls, value: str | None) -> str | None:
        return _clean_optional_str(value)

    @field_validator("email", mode="before")
    @classmethod
    def normalize_email(cls, value: str | None) -> str | None:
        cleaned = _clean_optional_str(value)
        return cleaned.lower() if cleaned else None

    @field_validator("phone", mode="before")
    @classmethod
    def validate_phone(cls, value: str | None) -> str | None:
        cleaned = _clean_optional_str(value)
        if cleaned is None:
            return None
        if not E164_PHONE_REGEX.match(cleaned):
            raise ValueError("Phone number must be in E.164 format (e.g. +919876543210)")
        return cleaned


class LeadCreate(LeadBase):
    """Payload for creating a new lead."""

    status: LeadStatus = "new"


class LeadUpdate(LeadBase):
    """Payload for partially updating an existing lead."""

    status: LeadStatus | None = None


class LeadResponse(BaseModel):
    """Serialized lead summary."""

    model_config = ConfigDict(from_attributes=True)

    id: UUID
    name: str | None
    email: str | None
    phone: str | None
    company: str | None
    status: LeadStatus
    created_at: datetime
    updated_at: datetime


class LeadEventSummary(BaseModel):
    """Safe event summary attached to lead detail (excludes raw_payload)."""

    model_config = ConfigDict(from_attributes=True)

    id: UUID
    channel: ChannelType
    external_id: str
    occurred_at: datetime
    message: str
    subject: str | None
    identity_conflict: bool
    created_at: datetime


class LeadDraftSummary(BaseModel):
    """Draft summary attached to lead detail."""

    model_config = ConfigDict(from_attributes=True)

    id: UUID
    run_id: UUID
    body: str
    citation_chunk_ids: list[str]
    status: Literal["pending", "approved", "rejected", "superseded"]
    revision: int
    created_at: datetime


class LeadDetailResponse(LeadResponse):
    """Detailed lead view including linked events and latest drafts."""

    events: list[LeadEventSummary] = Field(default_factory=list)
    latest_drafts: list[LeadDraftSummary] = Field(default_factory=list)


class LeadListResponse(BaseModel):
    """Paginated list of lead summaries."""

    items: list[LeadResponse]
    total: int
    limit: int
    offset: int
