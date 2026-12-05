import pytest
from sqlalchemy.exc import OperationalError

from app.config import get_settings
from app.models.chunk import Chunk
from app.models.document import Document
from app.models.user import User
from app.repositories.document_repository import DocumentRepository


def _unit_vec(index: int, dim: int) -> list[float]:
    vec = [0.0] * dim
    vec[index] = 1.0
    return vec


def test_pgvector_cosine_search_filters_active_and_source(
    request: pytest.FixtureRequest,
) -> None:
    """Verify real pgvector <=> cosine distance SQL query when PostgreSQL is reachable."""
    try:
        db_session = request.getfixturevalue("db_session")
    except OperationalError:
        pytest.skip("PostgreSQL database is unreachable in current environment")

    dim = get_settings().embedding_dim
    repo = DocumentRepository()

    admin = User(email="pgvec-test@example.com", password_hash="!x", role="admin")
    db_session.add(admin)
    db_session.flush()

    active_doc = Document(
        title="Active CRM",
        source="pgvec://crm",
        version=1,
        content_hash="a" * 64,
        state="active",
        created_by=admin.id,
    )
    pending_doc = Document(
        title="Pending CRM",
        source="pgvec://pending",
        version=1,
        content_hash="b" * 64,
        state="pending",
        created_by=admin.id,
    )
    retired_doc = Document(
        title="Retired CRM",
        source="pgvec://retired",
        version=1,
        content_hash="c" * 64,
        state="retired",
        created_by=admin.id,
    )
    other_active_doc = Document(
        title="Active Media",
        source="pgvec://media",
        version=1,
        content_hash="d" * 64,
        state="active",
        created_by=admin.id,
    )

    repo.create_with_chunks(
        db_session,
        active_doc,
        [Chunk(ordinal=0, text="Active CRM text", embedding=_unit_vec(0, dim), page_number=1, token_count=3)],
    )
    repo.create_with_chunks(
        db_session,
        pending_doc,
        [Chunk(ordinal=0, text="Pending text", embedding=_unit_vec(0, dim), page_number=None, token_count=2)],
    )
    repo.create_with_chunks(
        db_session,
        retired_doc,
        [Chunk(ordinal=0, text="Retired text", embedding=_unit_vec(0, dim), page_number=None, token_count=2)],
    )
    repo.create_with_chunks(
        db_session,
        other_active_doc,
        [Chunk(ordinal=0, text="Media text", embedding=_unit_vec(1, dim), page_number=None, token_count=2)],
    )

    results = repo.search_active_chunks(
        db_session,
        _unit_vec(0, dim),
        top_k=5,
        min_similarity=0.35,
    )
    assert len(results) == 1
    assert results[0].document_id == active_doc.id
    assert results[0].page_number == 1
    assert results[0].similarity == pytest.approx(1.0, abs=1e-5)

    filtered = repo.search_active_chunks(
        db_session,
        _unit_vec(0, dim),
        top_k=5,
        min_similarity=0.35,
        source="pgvec://media",
    )
    assert filtered == []
