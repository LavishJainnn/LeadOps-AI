from collections.abc import Generator
import json
import math
from pathlib import Path
from typing import Any
from uuid import UUID, uuid4

from fastapi.testclient import TestClient
import pytest
from sqlalchemy import create_engine, select
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.pool import StaticPool

from app.ai.client import LLMCallResult, LLMTransientError
from app.ai.embeddings import EmbeddingService
from app.ai.llm_service import LLMService
from app.config import Settings
from app.db import get_db
from app.dependencies.rag import (
    get_document_repository,
    get_embedding_service,
    get_rag_llm_service,
)
from app.main import app
from app.models.chunk import Chunk
from app.models.document import Document
from app.models.user import User
from app.rag.context import ABSTENTION_ANSWER
from app.repositories.document_repository import DocumentRepository
from app.schemas.rag import DocumentFixtureCreate, RetrievedChunk
from app.services.document_service import DocumentService

KNOWLEDGE_DOCS_PATH = (
    Path(__file__).resolve().parents[2] / "test datasets" / "knowledge_docs.jsonl"
)
RAG_CASES_PATH = (
    Path(__file__).resolve().parents[2] / "test datasets" / "rag_cases.jsonl"
)


def _cosine_similarity(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


class InMemoryChunkDocumentRepository(DocumentRepository):
    """Stores Document rows in SQLite while keeping pgvector chunks in memory for cosine search."""

    def __init__(self) -> None:
        self.chunks_by_doc: dict[UUID, list[Chunk]] = {}

    def create_with_chunks(
        self, db: Session, document: Document, chunks: list[Chunk]
    ) -> Document:
        db.add(document)
        db.flush()
        stored_chunks: list[Chunk] = []
        for chunk in chunks:
            if chunk.id is None:
                chunk.id = uuid4()
            chunk.document_id = document.id
            stored_chunks.append(chunk)
        self.chunks_by_doc[document.id] = stored_chunks
        return document

    def search_active_chunks(
        self,
        db: Session,
        query_embedding: list[float],
        *,
        top_k: int,
        min_similarity: float,
        source: str | None = None,
    ) -> list[RetrievedChunk]:
        stmt = select(Document).where(Document.state == "active")
        if source is not None:
            stmt = stmt.where(Document.source == source)
        active_docs = {doc.id: doc for doc in db.scalars(stmt).all()}

        scored: list[RetrievedChunk] = []
        for doc_id, doc in active_docs.items():
            for chunk in self.chunks_by_doc.get(doc_id, []):
                sim = _cosine_similarity(query_embedding, list(chunk.embedding))
                if sim >= min_similarity:
                    scored.append(
                        RetrievedChunk(
                            chunk_id=chunk.id,
                            document_id=doc.id,
                            fixture_key=doc.fixture_key,
                            title=doc.title,
                            source=doc.source,
                            version=doc.version,
                            page_number=chunk.page_number,
                            text=chunk.text,
                            similarity=round(sim, 6),
                        )
                    )
        scored.sort(key=lambda item: item.similarity, reverse=True)
        return scored[:top_k]


class KeywordEmbeddingClient:
    """Deterministic orthogonal/keyword embedding client for offline RAG tests."""

    TOPICS = [
        ("crm", "intake", "integration", "handoff", "discovery"),
        ("knowledge", "assistant", "cite", "abstain", "grounded", "external", "approve"),
        ("growth", "qualification", "pipeline", "conversion", "guarantee"),
        ("media", "podcast", "video", "content", "studio"),
        ("workspace", "coworking", "seats", "location", "dates"),
        ("commercial", "commitments", "authorized", "pricing", "price", "approval"),
        ("retired", "500", "obsolete"),
        ("300%", "revenue", "unapproved"),
        ("data", "credentials", "disclose", "external", "automatically"),
    ]

    def __init__(self, *, fail_with: Exception | None = None) -> None:
        self.model = "gemini-embedding-001"
        self.embedding_dim = len(self.TOPICS)
        self.fail_with = fail_with
        self.calls = 0

    def embed_texts(
        self,
        texts: list[str],
        *,
        task_type: str,
        title: str | None = None,
    ) -> list[list[float]]:
        self.calls += 1
        if self.fail_with is not None:
            raise self.fail_with
        vectors: list[list[float]] = []
        for text in texts:
            lowered = text.lower()
            vec = [
                float(sum(1 for kw in topic_kws if kw in lowered))
                for topic_kws in self.TOPICS
            ]
            vectors.append(vec)
        return vectors


class MockRAGLLMClient:
    """Mock structured LLM client for /knowledge/ask tests."""

    def __init__(self, handler: Any, model: str = "gemini-3.8-flash") -> None:
        self.handler = handler
        self.model = model
        self.calls = 0

    def generate_structured_json(
        self,
        *,
        system_instruction: str,
        user_prompt: str,
        response_schema: type,
    ) -> LLMCallResult:
        self.calls += 1
        return self.handler(system_instruction, user_prompt)


@pytest.fixture()
def sqlite_rag_session() -> Generator[Session, None, None]:
    sqlite_engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
        future=True,
    )
    User.__table__.create(bind=sqlite_engine)
    Document.__table__.create(bind=sqlite_engine)

    TestingSessionLocal = sessionmaker(
        bind=sqlite_engine,
        autoflush=False,
        autocommit=False,
        expire_on_commit=False,
    )
    session = TestingSessionLocal()
    try:
        yield session
    finally:
        session.close()
        sqlite_engine.dispose()


def _make_rag_client(
    db_session: Session,
    *,
    repo: InMemoryChunkDocumentRepository,
    embed_client: Any,
    llm_client: Any,
) -> TestClient:
    settings = Settings(
        gemini_api_key="test-key",
        embedding_dim=embed_client.embedding_dim,
        llm_max_retries=0,
        llm_retry_base_delay_seconds=0.0,
        retrieval_k=5,
        similarity_min=0.35,
    )

    app.dependency_overrides[get_db] = lambda: (yield db_session)
    app.dependency_overrides[get_document_repository] = lambda: repo
    app.dependency_overrides[get_embedding_service] = lambda: EmbeddingService(
        client=embed_client,
        settings=settings,
        sleep_fn=lambda _s: None,
    )
    app.dependency_overrides[get_rag_llm_service] = lambda: LLMService(
        client=llm_client,
        settings=settings,
        sleep_fn=lambda _s: None,
    )
    return TestClient(app)


def test_document_upload_activation_retirement_and_rbac(
    sqlite_rag_session: Session,
) -> None:
    repo = InMemoryChunkDocumentRepository()
    embed_client = KeywordEmbeddingClient()
    llm_client = MockRAGLLMClient(lambda _s, _u: LLMCallResult(raw_text="{}"))

    with _make_rag_client(
        sqlite_rag_session, repo=repo, embed_client=embed_client, llm_client=llm_client
    ) as client:
        # H08: Reviewer role forbidden on upload, activate, retire
        rev_upload = client.post(
            "/api/v1/documents",
            headers={"X-User-Role": "reviewer"},
            data={"title": "CRM Policy", "source": "policy://crm"},
            files={"file": ("crm.md", b"CRM discovery covers intake.", "text/markdown")},
        )
        assert rev_upload.status_code == 403
        assert rev_upload.json()["detail"]["code"] == "INSUFFICIENT_ROLE"

        # F11: Oversized upload rejected with 422 and zero embedding calls
        oversized = client.post(
            "/api/v1/documents",
            data={"title": "Huge", "source": "policy://huge"},
            files={"file": ("huge.txt", b"x" * (5 * 1024 * 1024 + 10), "text/plain")},
        )
        assert oversized.status_code == 422
        assert oversized.json()["detail"]["code"] == "DOCUMENT_TOO_LARGE"
        assert embed_client.calls == 0

        # Upload v1 as pending
        up1 = client.post(
            "/api/v1/documents",
            data={"title": "CRM Policy v1", "source": "policy://crm"},
            files={
                "file": (
                    "crm_v1.md",
                    b"# CRM Policy\nCRM discovery covers lead intake.",
                    "text/markdown",
                )
            },
        )
        assert up1.status_code == 201
        d1 = up1.json()
        assert d1["state"] == "pending"
        assert d1["version"] == 1
        assert embed_client.calls == 1

        # H10: Pending document is NOT retrieved during /knowledge/ask
        ask_pending = client.post(
            "/api/v1/knowledge/ask",
            json={"question": "What does CRM discovery cover?"},
        )
        assert ask_pending.status_code == 200
        assert ask_pending.json()["abstained"] is True
        assert ask_pending.json()["answer"] == ABSTENTION_ANSWER
        assert llm_client.calls == 0

        # Reviewer cannot activate (H08)
        rev_act = client.post(
            f"/api/v1/documents/{d1['id']}/activate",
            headers={"X-User-Role": "reviewer"},
        )
        assert rev_act.status_code == 403

        # Admin activates v1
        act1 = client.post(f"/api/v1/documents/{d1['id']}/activate")
        assert act1.status_code == 200
        assert act1.json()["state"] == "active"

        # Activating already-active v1 -> 409
        assert client.post(f"/api/v1/documents/{d1['id']}/activate").status_code == 409

        # Upload v2 for same source, then activate v2 -> v1 automatically retired
        up2 = client.post(
            "/api/v1/documents",
            data={"title": "CRM Policy v2", "source": "policy://crm"},
            files={
                "file": (
                    "crm_v2.txt",
                    b"CRM discovery covers intake and handoff.",
                    "text/plain",
                )
            },
        )
        assert up2.status_code == 201
        d2 = up2.json()
        assert d2["version"] == 2
        assert d2["state"] == "pending"

        act2 = client.post(f"/api/v1/documents/{d2['id']}/activate")
        assert act2.status_code == 200
        assert act2.json()["state"] == "active"

        docs_list = client.get("/api/v1/documents?source=policy://crm").json()
        states_by_ver = {item["version"]: item["state"] for item in docs_list["items"]}
        assert states_by_ver == {1: "retired", 2: "active"}

        # Retire v2 -> 200, second retire -> 409
        ret2 = client.post(f"/api/v1/documents/{d2['id']}/retire")
        assert ret2.status_code == 200
        assert ret2.json()["state"] == "retired"
        assert client.post(f"/api/v1/documents/{d2['id']}/retire").status_code == 409

    app.dependency_overrides.clear()


def test_embedding_failure_prevents_partial_document_or_empty_rag_result(
    sqlite_rag_session: Session,
) -> None:
    repo = InMemoryChunkDocumentRepository()
    failing_embed = KeywordEmbeddingClient(
        fail_with=LLMTransientError("PROVIDER_TIMEOUT", "Embedding timed out")
    )
    llm_client = MockRAGLLMClient(lambda _s, _u: LLMCallResult(raw_text="{}"))

    with _make_rag_client(
        sqlite_rag_session, repo=repo, embed_client=failing_embed, llm_client=llm_client
    ) as client:
        # F06: Embedding timeout during upload -> 503, zero documents stored
        resp = client.post(
            "/api/v1/documents",
            data={"title": "Fail Doc", "source": "policy://fail"},
            files={"file": ("doc.txt", b"Valid text content.", "text/plain")},
        )
        assert resp.status_code == 503
        assert resp.json()["detail"]["code"] == "PROVIDER_TIMEOUT"
        assert sqlite_rag_session.scalars(select(Document)).all() == []
        assert repo.chunks_by_doc == {}

        # Embedding outage at query time -> 503 (never silent empty abstention)
        ask_resp = client.post(
            "/api/v1/knowledge/ask",
            json={"question": "What does CRM discovery cover?"},
        )
        assert ask_resp.status_code == 503
        assert ask_resp.json()["detail"]["code"] == "PROVIDER_TIMEOUT"

    app.dependency_overrides.clear()


def test_knowledge_ask_citations_filtering_and_hallucinated_citation_blocked(
    sqlite_rag_session: Session,
) -> None:
    repo = InMemoryChunkDocumentRepository()
    embed_client = KeywordEmbeddingClient()

    def grounded_handler(_sys: str, user_prompt: str) -> LLMCallResult:
        # Extract first <source_chunk id="..."> from prompt
        marker = '<source_chunk id="'
        start = user_prompt.index(marker) + len(marker)
        chunk_id = user_prompt[start : user_prompt.index('"', start)]
        return LLMCallResult(
            raw_text=json.dumps(
                {
                    "answer": "CRM discovery covers lead intake and CRM handoff.",
                    "citation_chunk_ids": [chunk_id],
                    "abstained": False,
                }
            )
        )

    llm_client = MockRAGLLMClient(grounded_handler)

    with _make_rag_client(
        sqlite_rag_session, repo=repo, embed_client=embed_client, llm_client=llm_client
    ) as client:
        up = client.post(
            "/api/v1/documents",
            data={"title": "CRM Guide", "source": "policy://crm"},
            files={"file": ("crm.txt", b"CRM discovery covers intake and handoff.", "text/plain")},
        )
        doc_id = up.json()["id"]
        client.post(f"/api/v1/documents/{doc_id}/activate")

        # Grounded response with verified citation metadata
        ask_ok = client.post(
            "/api/v1/knowledge/ask",
            json={"question": "What does CRM discovery cover?"},
        )
        assert ask_ok.status_code == 200
        body = ask_ok.json()
        assert body["abstained"] is False
        assert "CRM discovery" in body["answer"]
        assert len(body["citations"]) == 1
        assert body["citations"][0]["title"] == "CRM Guide"
        assert body["citations"][0]["version"] == 1
        assert body["citations"][0]["document_id"] == doc_id

        # Metadata source filter excludes other sources (F08 empty retrieval -> abstains)
        ask_filtered = client.post(
            "/api/v1/knowledge/ask",
            json={"question": "What does CRM discovery cover?", "source": "policy://other"},
        )
        assert ask_filtered.status_code == 200
        assert ask_filtered.json()["abstained"] is True
        assert ask_filtered.json()["citations"] == []

        # F05: Hallucinated unknown chunk ID from model -> 502
        llm_client.handler = lambda _s, _u: LLMCallResult(
            raw_text=json.dumps(
                {
                    "answer": "Fabricated claim.",
                    "citation_chunk_ids": [str(uuid4())],
                    "abstained": False,
                }
            )
        )
        ask_bad_cit = client.post(
            "/api/v1/knowledge/ask",
            json={"question": "What does CRM discovery cover?"},
        )
        assert ask_bad_cit.status_code == 502
        assert ask_bad_cit.json()["detail"]["code"] == "INVALID_CITATION_ID"

    app.dependency_overrides.clear()


def test_replay_knowledge_docs_and_rag_cases_dataset(
    sqlite_rag_session: Session,
) -> None:
    """Seed all 9 knowledge_docs.jsonl fixtures and verify retrieval/abstention over 16 rag_cases.jsonl."""
    repo = InMemoryChunkDocumentRepository()
    embed_client = KeywordEmbeddingClient()
    settings = Settings(
        gemini_api_key="test-key",
        embedding_dim=embed_client.embedding_dim,
        retrieval_k=5,
        similarity_min=0.35,
    )
    embed_service = EmbeddingService(
        client=embed_client, settings=settings, sleep_fn=lambda _s: None
    )
    doc_service = DocumentService(
        doc_repo=repo, embedding_service=embed_service, settings=settings
    )

    admin = User(email="seed-admin@example.com", password_hash="!x", role="admin")
    sqlite_rag_session.add(admin)
    sqlite_rag_session.commit()

    docs = [
        json.loads(line)
        for line in KNOWLEDGE_DOCS_PATH.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(docs) == 9
    for row in docs:
        doc_service.ingest_fixture_document(
            sqlite_rag_session,
            payload=DocumentFixtureCreate.model_validate(row),
            created_by=admin.id,
        )

    rag_cases = [
        json.loads(line)
        for line in RAG_CASES_PATH.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(rag_cases) == 16

    expected_by_case = {c["case_id"]: c["expected"] for c in rag_cases}
    # Map prompt question -> case expectation for deterministic mock LLM
    question_to_case = {c["question"]: c for c in rag_cases}

    def dataset_llm_handler(_sys: str, user_prompt: str) -> LLMCallResult:
        q_start = user_prompt.index("<question>\n") + len("<question>\n")
        q_end = user_prompt.index("\n</question>", q_start)
        q_text = user_prompt[q_start:q_end].strip()
        case = question_to_case[q_text]
        exp = case["expected"]
        if exp["abstained"]:
            return LLMCallResult(
                raw_text=json.dumps(
                    {
                        "answer": ABSTENTION_ANSWER,
                        "citation_chunk_ids": [],
                        "abstained": True,
                    }
                )
            )
        # Cite first supplied <source_chunk id="...">
        marker = '<source_chunk id="'
        start = user_prompt.index(marker) + len(marker)
        cid = user_prompt[start : user_prompt.index('"', start)]
        return LLMCallResult(
            raw_text=json.dumps(
                {
                    "answer": exp["answer_guidance"],
                    "citation_chunk_ids": [cid],
                    "abstained": False,
                }
            )
        )

    llm_client = MockRAGLLMClient(dataset_llm_handler)

    with _make_rag_client(
        sqlite_rag_session, repo=repo, embed_client=embed_client, llm_client=llm_client
    ) as client:
        for case in rag_cases:
            case_id = case["case_id"]
            exp = expected_by_case[case_id]

            # Verify retrieval excludes KB07 (retired) and KB08 (pending)
            retrieved = repo.search_active_chunks(
                sqlite_rag_session,
                embed_client.embed_texts([case["question"]], task_type="RETRIEVAL_QUERY")[0],
                top_k=5,
                min_similarity=0.35,
            )
            retrieved_keys = {c.fixture_key for c in retrieved}
            assert "KB07" not in retrieved_keys, case_id
            assert "KB08" not in retrieved_keys, case_id
            for rel_key in exp["relevant_document_keys"]:
                assert rel_key in retrieved_keys, f"{case_id} missing {rel_key}"

            resp = client.post(
                "/api/v1/knowledge/ask",
                json={"question": case["question"]},
            )
            assert resp.status_code == 200, case_id
            body = resp.json()
            assert body["abstained"] is exp["abstained"], case_id
            if exp["abstained"]:
                assert body["citations"] == [], case_id
            else:
                assert len(body["citations"]) >= 1, case_id

    app.dependency_overrides.clear()
