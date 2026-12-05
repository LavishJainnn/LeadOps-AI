from functools import lru_cache
from pydantic import field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings loaded from environment variables."""

    app_name: str = "LeadOps AI"
    app_version: str = "0.1.0"
    api_v1_prefix: str = "/api/v1"

    database_url: str = "postgresql+psycopg://postgres:postgres@localhost:5432/leadops_ai"

    # Gemini API configuration
    gemini_api_key: str = ""
    llm_model: str = "gemini-3.1-flash-lite"
    embedding_model: str = "gemini-embedding-001"
    embedding_dim: int = 1536
    extraction_prompt_version: str = "extract-v1"
    rag_prompt_version: str = "rag-v1"
    draft_prompt_version: str = "draft-v1"
    llm_max_retries: int = 2
    llm_retry_base_delay_seconds: float = 0.5
    llm_max_output_tokens: int = 1024
    llm_max_input_chars: int = 8000

    retrieval_k: int = 5
    similarity_min: float = 0.35
    chunk_target_tokens: int = 350
    chunk_overlap_tokens: int = 50
    max_document_bytes: int = 5 * 1024 * 1024
    max_csv_bytes: int = 5 * 1024 * 1024
    max_csv_rows: int = 1000
    rag_max_context_chars: int = 12000
    embedding_batch_size: int = 32

    jwt_secret: str = "change-me-to-a-long-random-secret"
    api_timeout_seconds: int = 45
    log_level: str = "INFO"
    cors_origins: list[str] = [
        "http://localhost:5173",
        "http://127.0.0.1:5173",
    ]

    @field_validator("database_url", mode="before")
    @classmethod
    def normalize_database_url(cls, value: str) -> str:
        """Ensure SQLAlchemy uses the psycopg (v3) driver for Postgres URLs."""
        if not isinstance(value, str):
            return value
        trimmed = value.strip()
        if trimmed.startswith("postgres://"):
            return "postgresql+psycopg://" + trimmed[len("postgres://") :]
        if trimmed.startswith("postgresql://"):
            return "postgresql+psycopg://" + trimmed[len("postgresql://") :]
        return trimmed

    model_config = SettingsConfigDict(
        env_file=(".env", "../.env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )


@lru_cache
def get_settings() -> Settings:
    """Return a cached Settings instance."""
    return Settings()
