from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.api.documents import router as documents_router
from app.api.drafts import router as drafts_router
from app.api.health import router as health_router
from app.api.imports import router as imports_router
from app.api.ingest import router as ingest_router
from app.api.knowledge import router as knowledge_router
from app.api.leads import router as leads_router
from app.api.runs import router as runs_router
from app.config import get_settings
from app.exceptions import DomainError


def create_app() -> FastAPI:
    """Construct and configure the FastAPI application."""
    settings = get_settings()

    application = FastAPI(
        title=settings.app_name,
        version=settings.app_version,
        description="LeadOps AI Intelligent Sales & Knowledge Assistant backend API.",
        docs_url="/docs",
        redoc_url="/redoc",
        openapi_url="/openapi.json",
    )

    application.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @application.exception_handler(DomainError)
    def handle_domain_error(_request: Request, exc: DomainError) -> JSONResponse:
        return JSONResponse(
            status_code=exc.status_code,
            content={"detail": {"code": exc.code, "message": exc.message}},
        )

    application.include_router(health_router, prefix=settings.api_v1_prefix)
    application.include_router(ingest_router, prefix=settings.api_v1_prefix)
    application.include_router(imports_router, prefix=settings.api_v1_prefix)
    application.include_router(leads_router, prefix=settings.api_v1_prefix)
    application.include_router(runs_router, prefix=settings.api_v1_prefix)
    application.include_router(documents_router, prefix=settings.api_v1_prefix)
    application.include_router(knowledge_router, prefix=settings.api_v1_prefix)
    application.include_router(drafts_router, prefix=settings.api_v1_prefix)

    return application


app = create_app()
