from datetime import datetime
from typing import Any, Literal
from uuid import UUID

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    ValidationInfo,
    field_validator,
    model_validator,
)

ServiceCategory = Literal["tech", "growth", "media", "coworking", "other", "unknown"]
UrgencyLevel = Literal["urgent", "normal", "low"]
QualificationStatus = Literal["ready", "needs_info", "out_of_scope"]
RunState = Literal["running", "succeeded", "failed"]


class LeadExtractionSchema(BaseModel):
    """Schema sent to Gemini structured-output generation (no strict extra/context checks)."""

    category: ServiceCategory
    requirements: list[str] = Field(default_factory=list, max_length=10)
    budget_inr: int | None = Field(default=None, ge=0)
    urgency: UrgencyLevel | None = None
    evidence_quotes: list[str] = Field(default_factory=list, max_length=10)


class LeadExtractionPayload(BaseModel):
    """Strictly validated structured lead extraction output."""

    model_config = ConfigDict(extra="forbid")

    category: ServiceCategory
    requirements: list[str] = Field(default_factory=list, max_length=10)
    budget_inr: int | None = Field(default=None, ge=0)
    urgency: UrgencyLevel | None = None
    evidence_quotes: list[str] = Field(default_factory=list, max_length=10)

    @field_validator("budget_inr", mode="before")
    @classmethod
    def validate_budget_inr(cls, value: Any) -> Any:
        """Reject booleans and floats while allowing non-negative ints or null."""
        if value is None:
            return None
        if isinstance(value, bool) or isinstance(value, float):
            raise ValueError("budget_inr must be a non-negative integer or null")
        return value

    @field_validator("requirements", mode="before")
    @classmethod
    def validate_requirements(cls, value: Any) -> Any:
        """Strip whitespace from requirements and reject non-string or oversized lists."""
        if not isinstance(value, list):
            raise ValueError("requirements must be a list of strings")
        cleaned: list[str] = []
        for item in value:
            if not isinstance(item, str):
                raise ValueError("Each requirement must be a string")
            stripped = item.strip()
            if stripped:
                cleaned.append(stripped)
        return cleaned

    @field_validator("evidence_quotes", mode="before")
    @classmethod
    def validate_evidence_quotes_list(cls, value: Any) -> Any:
        """Ensure evidence_quotes is a list of strings."""
        if not isinstance(value, list):
            raise ValueError("evidence_quotes must be a list of strings")
        for item in value:
            if not isinstance(item, str):
                raise ValueError("Each evidence quote must be a string")
        return value

    @model_validator(mode="after")
    def validate_evidence_substrings(self, info: ValidationInfo) -> "LeadExtractionPayload":
        """Enforce non-empty evidence quotes and strict verbatim substring match when context provided."""
        source_message = (info.context or {}).get("source_message")
        for quote in self.evidence_quotes:
            if not quote.strip():
                raise ValueError("evidence_quotes entries must not be empty or whitespace")
            if source_message is not None and quote not in source_message:
                raise ValueError(
                    "Each evidence quote must be a strict verbatim substring of the original message"
                )
        return self


class StoredLeadExtraction(LeadExtractionPayload):
    """Validated extraction persisted in runs.extraction alongside deterministic qualification."""

    qualification: QualificationStatus


class RunResponse(BaseModel):
    """API response contract for extraction execution and run inspection."""

    model_config = ConfigDict(from_attributes=True)

    id: UUID
    event_id: UUID
    state: RunState
    extraction: StoredLeadExtraction | None = None
    model: str
    prompt_version: str
    error_code: str | None = None
    latency_ms: int | None = None
    created_at: datetime
    finished_at: datetime | None = None
