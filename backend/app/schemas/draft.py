from datetime import datetime
from typing import Any, Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from app.normalization import clean_optional_str, clean_required_str
from app.schemas.extraction import RunResponse, StoredLeadExtraction
from app.schemas.lead import LeadStatus
from app.schemas.rag import CitationItem

DraftStatus = Literal["pending", "approved", "rejected", "superseded"]
ReviewDecision = Literal["approve", "edit_approve", "reject"]


class DraftGenerationSchema(BaseModel):
    """Structured output schema passed to Gemini for grounded reply draft generation."""

    body: str
    citation_chunk_ids: list[str] = Field(default_factory=list, max_length=10)
    abstained: bool
    clarification_needed: bool


class DraftGenerationPayload(BaseModel):
    """Strictly validated draft generation payload returned by the LLM."""

    model_config = ConfigDict(extra="forbid")

    body: str = Field(min_length=1, max_length=4000)
    citation_chunk_ids: list[str] = Field(default_factory=list, max_length=10)
    abstained: bool
    clarification_needed: bool

    @field_validator("body", mode="before")
    @classmethod
    def trim_body(cls, value: Any) -> Any:
        return clean_required_str(value)

    @field_validator("citation_chunk_ids", mode="before")
    @classmethod
    def validate_citation_ids_list(cls, value: Any) -> Any:
        if not isinstance(value, list):
            raise ValueError("citation_chunk_ids must be a list of strings")
        for item in value:
            if not isinstance(item, str):
                raise ValueError("Each citation_chunk_id must be a string")
        return value


class ReviewResponse(BaseModel):
    """Immutable audit record of a human reviewer's decision on a draft."""

    model_config = ConfigDict(from_attributes=True)

    id: UUID
    draft_id: UUID
    reviewer_id: UUID
    decision: ReviewDecision
    original_body: str
    final_body: str | None = None
    reason: str | None = None
    created_at: datetime


class DraftResponse(BaseModel):
    """Draft item returned in review queue and detail responses."""

    id: UUID
    run_id: UUID
    event_id: UUID
    lead_id: UUID
    body: str
    citation_chunk_ids: list[str] = Field(default_factory=list)
    citations: list[CitationItem] = Field(default_factory=list)
    status: DraftStatus
    revision: int
    created_at: datetime
    lead_name: str | None = None
    lead_email: str | None = None
    lead_phone: str | None = None
    lead_status: LeadStatus | None = None
    extraction: StoredLeadExtraction | None = None
    reviews: list[ReviewResponse] = Field(default_factory=list)


class DraftListResponse(BaseModel):
    """Paginated list of drafts for the human review queue."""

    items: list[DraftResponse]
    total: int
    limit: int
    offset: int


class ProcessEventResponse(BaseModel):
    """Response returned after end-to-end event processing (extract -> retrieve -> draft)."""

    run_id: UUID
    draft_id: UUID
    run: RunResponse
    draft: DraftResponse
    abstained: bool
    clarification_needed: bool


class DraftReviewRequest(BaseModel):
    """Human review decision payload with optimistic revision lock."""

    model_config = ConfigDict(extra="forbid")

    decision: ReviewDecision
    revision: int = Field(ge=1)
    edited_body: str | None = Field(default=None, max_length=4000)
    reason: str | None = Field(default=None, max_length=2000)

    @field_validator("edited_body", "reason", mode="before")
    @classmethod
    def clean_optional_fields(cls, value: Any) -> Any:
        return clean_optional_str(value)

    @model_validator(mode="after")
    def validate_decision_fields(self) -> "DraftReviewRequest":
        if self.decision == "edit_approve":
            if self.edited_body is None or not self.edited_body.strip():
                raise ValueError("edited_body is required when decision is edit_approve")
        else:
            if self.edited_body is not None:
                raise ValueError("edited_body is only allowed when decision is edit_approve")

        if self.decision == "reject":
            if self.reason is None or not self.reason.strip():
                raise ValueError("reason is required when decision is reject")

        return self


class DraftExportResponse(BaseModel):
    """Approved reply payload returned for simulated outbound handoff."""

    draft_id: UUID
    lead_id: UUID
    status: Literal["approved"]
    body: str
    citation_chunk_ids: list[str] = Field(default_factory=list)
    handoff_mode: Literal["simulated"] = "simulated"
