"""Seed local RBAC users and synthetic knowledge corpus fixtures into PostgreSQL.

Usage (from repo root):
    .\\backend\\.venv\\Scripts\\python.exe -m scripts.seed
"""

import argparse
from dataclasses import dataclass
from typing import Any
from uuid import UUID

from sqlalchemy import select
from sqlalchemy.orm import Session

from scripts import ensure_backend_on_path, load_jsonl

ensure_backend_on_path()

from app.ai.embeddings import EmbeddingService  # noqa: E402
from app.config import get_settings  # noqa: E402
from app.db import SessionLocal  # noqa: E402
from app.dependencies.actor import (  # noqa: E402
    LOCAL_DEFAULT_ADMIN_EMAIL,
    LOCAL_DEFAULT_REVIEWER_EMAIL,
)
from app.models.document import Document  # noqa: E402
from app.models.user import User  # noqa: E402
from app.repositories.document_repository import DocumentRepository  # noqa: E402
from app.schemas.rag import DocumentFixtureCreate  # noqa: E402
from app.services.document_service import DocumentService  # noqa: E402


@dataclass(frozen=True)
class SeedResult:
    """Summary of seeded users and knowledge documents."""

    admin_user_id: UUID
    reviewer_user_id: UUID
    documents_seeded: int
    documents_existing: int
    active_count: int
    pending_count: int
    retired_count: int


def ensure_default_users(db: Session) -> tuple[User, User]:
    """Create local admin and reviewer users idempotently without storing real passwords."""
    admin = db.scalars(
        select(User).where(User.email == LOCAL_DEFAULT_ADMIN_EMAIL)
    ).first()
    if admin is None:
        admin = User(
            email=LOCAL_DEFAULT_ADMIN_EMAIL,
            password_hash="!local-dev-placeholder",
            role="admin",
        )
        db.add(admin)

    reviewer = db.scalars(
        select(User).where(User.email == LOCAL_DEFAULT_REVIEWER_EMAIL)
    ).first()
    if reviewer is None:
        reviewer = User(
            email=LOCAL_DEFAULT_REVIEWER_EMAIL,
            password_hash="!local-dev-placeholder",
            role="reviewer",
        )
        db.add(reviewer)

    db.commit()
    db.refresh(admin)
    db.refresh(reviewer)
    return admin, reviewer


def seed_knowledge_corpus(
    db: Session,
    *,
    doc_repo: DocumentRepository | None = None,
    embedding_service: EmbeddingService | None = None,
    docs: list[dict[str, Any]] | None = None,
) -> SeedResult:
    """Seed knowledge_docs.jsonl idempotently, keeping active/pending/retired states."""
    settings = get_settings()
    admin, reviewer = ensure_default_users(db)

    repo = doc_repo or DocumentRepository()
    embed_svc = embedding_service or EmbeddingService(settings=settings)
    doc_service = DocumentService(
        doc_repo=repo,
        embedding_service=embed_svc,
        settings=settings,
    )

    rows = docs if docs is not None else load_jsonl("knowledge_docs.jsonl")
    seeded = 0
    existing_count = 0
    active_count = 0
    pending_count = 0
    retired_count = 0

    for row in rows:
        payload = DocumentFixtureCreate.model_validate(row)
        existing = (
            repo.get_by_fixture_key(db, payload.fixture_key)
            if payload.fixture_key
            else None
        )
        if existing is not None:
            doc = existing
            existing_count += 1
        else:
            doc = doc_service.ingest_fixture_document(
                db,
                payload=payload,
                created_by=admin.id,
            )
            seeded += 1

        if doc.state == "active":
            active_count += 1
        elif doc.state == "pending":
            pending_count += 1
        elif doc.state == "retired":
            retired_count += 1

    # Ensure total document state count reflects stored fixture rows even if pre-existing
    all_fixture_keys = [r.get("fixture_key") for r in rows if r.get("fixture_key")]
    if all_fixture_keys:
        stored_docs = list(
            db.scalars(
                select(Document).where(Document.fixture_key.in_(all_fixture_keys))
            ).all()
        )
        active_count = sum(1 for d in stored_docs if d.state == "active")
        pending_count = sum(1 for d in stored_docs if d.state == "pending")
        retired_count = sum(1 for d in stored_docs if d.state == "retired")

    return SeedResult(
        admin_user_id=admin.id,
        reviewer_user_id=reviewer.id,
        documents_seeded=seeded,
        documents_existing=existing_count,
        active_count=active_count,
        pending_count=pending_count,
        retired_count=retired_count,
    )


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Seed default users and synthetic knowledge_docs.jsonl into LeadOps AI."
    )
    parser.parse_args()

    with SessionLocal() as db:
        result = seed_knowledge_corpus(db)
        print(
            f"Seed complete: seeded={result.documents_seeded} existing={result.documents_existing} "
            f"(active={result.active_count}, pending={result.pending_count}, retired={result.retired_count})"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
