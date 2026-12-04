from pydantic import BaseModel


class ErrorDetail(BaseModel):
    """Structured error payload inside detail."""

    code: str
    message: str


class ErrorResponse(BaseModel):
    """Standard API error envelope."""

    detail: ErrorDetail


class HealthResponse(BaseModel):
    """Liveness response without sensitive configuration."""

    status: str = "ok"
