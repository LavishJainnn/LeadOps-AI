from datetime import datetime
from typing import Any, Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, field_validator

from app.normalization import clean_optional_str, clean_required_str

DocumentState = Literal["pending", "active", "retired"]


class DocumentResponse(BaseModel):
    """Serialized knowledge document metadata without raw chunk vectors."""

    model_config = ConfigDict(from_attributes=True)

    id: UUID
    fixture_key: str | None = None
    title: str
    source: str
    version: int
    content_hash: str
    state: DocumentState
    created_by: UUID
    created_at: datetime


class DocumentListResponse(BaseModel):
    """Paginated list of knowledge documents."""

    items: list[DocumentResponse]
    total: int
    limit: int
    offset: int


class DocumentFixtureCreate(BaseModel):
    """Structured synthetic document input for fixture/corpus seeding."""

    model_config = ConfigDict(extra="forbid")

    fixture_key: str | None = Field(default=None, min_length=1, max_length=128)
    title: str = Field(min_length=1, max_length=255)
    source: str = Field(min_length=1, max_length=255)
    version: int | None = Field(default=None, ge=1)
    content: str = Field(min_length=1)
    state: DocumentState = "pending"

    @field_validator("title", "source", "content", mode="before")
    @classmethod
    def trim_required(cls, value: Any) -> Any:
        return clean_required_str(value)

    @field_validator("fixture_key", mode="before")
    @classmethod
    def trim_optional(cls, value: Any) -> Any:
        return clean_optional_str(value)


class RetrievedChunk(BaseModel):
    """Active chunk returned from vector similarity search."""

    chunk_id: UUID
    document_id: UUID
    fixture_key: str | None = None
    title: str
    source: str
    version: int
    page_number: int | None = None
    text: str
    similarity: float


class CitationItem(BaseModel):
    """Verified source citation attached to a grounded RAG response."""

    chunk_id: UUID
    document_id: UUID
    title: str
    source: str
    version: int
    page_number: int | None = None
    excerpt: str
    similarity: float | None = None


class KnowledgeAnswerSchema(BaseModel):
    """Structured output schema returned by Gemini for grounded RAG answers."""

    answer: str
    citation_chunk_ids: list[str] = Field(default_factory=list, max_length=10)
    abstained: bool


class KnowledgeAskRequest(BaseModel):
    """Request payload for asking a grounded service knowledge question."""

    model_config = ConfigDict(extra="forbid")

    question: str = Field(min_length=1, max_length=2000)
    source: str | None = Field(default=None, max_length=255)

    @field_validator("question", mode="before")
    @classmethod
    def strip_question(cls, value: Any) -> Any:
        return clean_required_str(value)

    @field_validator("source", mode="before")
    @classmethod
    def strip_source(cls, value: Any) -> Any:
        return clean_optional_str(value)


class KnowledgeAskResponse(BaseModel):
    """Grounded answer or explicit abstention with verified source citations."""

    answer: str
    abstained: bool
    citations: list[CitationItem] = Field(default_factory=list)
