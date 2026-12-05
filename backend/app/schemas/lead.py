from datetime import datetime
from typing import Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, EmailStr, Field, computed_field, field_validator

from app.normalization import (
    E164_PHONE_REGEX,
    clean_optional_str,
    normalize_e164_phone,
    normalize_email_str,
)
from app.schemas.extraction import QualificationStatus, RunResponse, StoredLeadExtraction

LeadStatus = Literal["new", "review", "approved", "rejected"]
ChannelType = Literal["web", "email", "whatsapp", "csv"]


class LeadBase(BaseModel):
    """Shared canonical validated fields for Lead payloads."""

    model_config = ConfigDict(extra="forbid")

    name: str | None = Field(default=None, max_length=255)
    email: EmailStr | None = None
    phone: str | None = Field(default=None, max_length=32)
    company: str | None = Field(default=None, max_length=255)

    @field_validator("name", "company", mode="before")
    @classmethod
    def normalize_text(cls, value: str | None) -> str | None:
        return clean_optional_str(value)

    @field_validator("email", mode="before")
    @classmethod
    def normalize_email(cls, value: str | None) -> str | None:
        return normalize_email_str(value)

    @field_validator("phone", mode="before")
    @classmethod
    def validate_phone(cls, value: str | None) -> str | None:
        return normalize_e164_phone(value)


class LeadCreate(LeadBase):
    """Payload for creating a new canonical lead."""

    status: LeadStatus = "new"


CanonicalLead = LeadCreate


class LeadUpdate(LeadBase):
    """Payload for partially updating an existing lead."""

    status: LeadStatus | None = None


class LeadResponse(BaseModel):
    """Serialized canonical lead summary."""

    model_config = ConfigDict(from_attributes=True)

    id: UUID
    name: str | None
    email: str | None
    phone: str | None
    company: str | None
    status: LeadStatus
    created_at: datetime
    updated_at: datetime

    @computed_field
    @property
    def missing_contact(self) -> bool:
        """Flag leads that lack both normalized email and phone contact routes."""
        return self.email is None and self.phone is None


class LeadEventSummary(BaseModel):
    """Safe event summary attached to lead detail (excludes raw_payload)."""

    model_config = ConfigDict(from_attributes=True)

    id: UUID
    lead_id: UUID | None = None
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
    """Detailed lead view including linked events, latest drafts, and latest extraction."""

    events: list[LeadEventSummary] = Field(default_factory=list)
    latest_drafts: list[LeadDraftSummary] = Field(default_factory=list)
    latest_qualification: QualificationStatus | None = None
    latest_extraction: StoredLeadExtraction | None = None
    latest_run: RunResponse | None = None


class EventListResponse(BaseModel):
    """Paginated list of inbound events (excluding raw_payload)."""

    items: list[LeadEventSummary]
    total: int
    limit: int
    offset: int


class LeadListResponse(BaseModel):
    """Paginated list of lead summaries."""

    items: list[LeadResponse]
    total: int
    limit: int
    offset: int


__all__ = [
    "E164_PHONE_REGEX",
    "LeadStatus",
    "ChannelType",
    "LeadBase",
    "LeadCreate",
    "CanonicalLead",
    "LeadUpdate",
    "LeadResponse",
    "LeadEventSummary",
    "LeadDraftSummary",
    "LeadDetailResponse",
    "LeadListResponse",
]
