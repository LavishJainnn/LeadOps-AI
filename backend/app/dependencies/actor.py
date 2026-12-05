from dataclasses import dataclass
from typing import Literal
from uuid import UUID

from fastapi import Depends, Header
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.exceptions import DomainError
from app.models.user import User

ActorRole = Literal["admin", "reviewer"]
LOCAL_DEFAULT_ADMIN_EMAIL = "admin@leadops.local"
LOCAL_DEFAULT_REVIEWER_EMAIL = "reviewer@leadops.local"


@dataclass(frozen=True)
class Actor:
    """Lightweight request actor context (replaceable by JWT claims in Auth phase)."""

    user_id: UUID | None
    role: ActorRole


def get_current_actor(
    x_user_role: str | None = Header(default=None, alias="X-User-Role"),
    x_user_id: str | None = Header(default=None, alias="X-User-Id"),
) -> Actor:
    """Resolve caller role and optional user ID from request headers."""
    role_raw = (x_user_role or "admin").strip().lower()
    if role_raw not in ("admin", "reviewer"):
        raise DomainError(403, "INSUFFICIENT_ROLE", "Invalid or insufficient user role.")

    parsed_user_id: UUID | None = None
    if x_user_id is not None and x_user_id.strip():
        try:
            parsed_user_id = UUID(x_user_id.strip())
        except ValueError as exc:
            raise DomainError(422, "INVALID_ACTOR_ID", "X-User-Id must be a valid UUID.") from exc

    return Actor(user_id=parsed_user_id, role=role_raw)  # type: ignore[arg-type]


def require_admin(actor: Actor = Depends(get_current_actor)) -> Actor:
    """Enforce admin-only access for document uploads, activations, and retirements."""
    if actor.role != "admin":
        raise DomainError(
            403,
            "INSUFFICIENT_ROLE",
            "Admin role is required to manage knowledge documents.",
        )
    return actor


def resolve_actor_user_id(db: Session, actor: Actor) -> UUID:
    """Resolve a persisted User ID for audit foreign keys such as documents.created_by or reviews.reviewer_id."""
    if actor.user_id is not None:
        existing = db.get(User, actor.user_id)
        if existing is None:
            raise DomainError(403, "UNKNOWN_ACTOR", "Referenced user does not exist.")
        return existing.id

    default_email = (
        LOCAL_DEFAULT_REVIEWER_EMAIL
        if actor.role == "reviewer"
        else LOCAL_DEFAULT_ADMIN_EMAIL
    )
    stmt = select(User).where(User.email == default_email)
    default_user = db.scalars(stmt).first()
    if default_user is not None:
        return default_user.id

    default_user = User(
        email=default_email,
        password_hash="!local-dev-placeholder",
        role=actor.role,
    )
    db.add(default_user)
    db.flush()
    return default_user.id
