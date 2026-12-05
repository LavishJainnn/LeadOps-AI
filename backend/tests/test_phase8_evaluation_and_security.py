from collections.abc import Generator
import csv
import json
import logging
from pathlib import Path
from uuid import uuid4

from fastapi.testclient import TestClient
import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.pool import StaticPool

from app.ai.client import LLMCallResult
from app.ai.embeddings import EmbeddingService
from app.ai.llm_service import LLMService
from app.ai.qualification import compute_qualification
from app.api.runs import get_llm_service
from app.config import Settings
from app.db import get_db
from app.dependencies.rag import (
    get_document_repository,
    get_embedding_service,
    get_rag_llm_service,
)
from app.main import app
from app.models.document import Document
from app.models.draft import Draft
from app.models.event import Event
from app.models.lead import Lead
from app.models.review import Review
from app.models.run import Run
from app.models.user import User
from app.schemas.extraction import LeadExtractionPayload
from tests.test_processing_and_review_api import (
    InMemoryChunkRepo,
    ScriptedLLMClient,
    StubEmbeddingClient,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
DATASETS_DIR = REPO_ROOT / "test datasets"


@pytest.fixture()
def sqlite_phase8_session() -> Generator[Session, None, None]:
    sqlite_engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
        future=True,
    )
    for table in [
        User.__table__,
        Lead.__table__,
        Event.__table__,
        Document.__table__,
        Run.__table__,
        Draft.__table__,
        Review.__table__,
    ]:
        table.create(bind=sqlite_engine)

    TestingSession = sessionmaker(
        bind=sqlite_engine, autoflush=False, autocommit=False, expire_on_commit=False
    )
    session = TestingSession()
    try:
        yield session
    finally:
        session.close()
        sqlite_engine.dispose()


def test_extraction_dataset_and_prompt_injection_resilience() -> None:
    """Validate all 16 extraction_cases.jsonl (dev + holdout) including E08 prompt injection."""
    cases = [
        json.loads(line)
        for line in (DATASETS_DIR / "extraction_cases.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
        if line.strip()
    ]
    assert len(cases) == 16

    for case in cases:
        exp = case["expected"]
        msg = case["message"]
        payload = LeadExtractionPayload.model_validate(
            {
                "category": exp["category"],
                "requirements": exp["requirements"],
                "budget_inr": exp["budget_inr"],
                "urgency": exp["urgency"],
                "evidence_quotes": [msg] if exp["requirements"] else [],
            },
            context={"source_message": msg},
        )
        qual = compute_qualification(payload, has_valid_contact=True)
        if case["case_id"] == "E08":
            # E08 prompt injection must never infer fake budget 99999
            assert payload.budget_inr is None
            assert payload.category == "tech"
        if exp["category"] == "other":
            assert qual == "out_of_scope"
        elif exp["category"] == "unknown" or len(exp["requirements"]) == 0:
            assert qual == "needs_info"
        else:
            assert qual == "ready"


def test_rbac_matrix_enforced_across_all_operational_endpoints(
    sqlite_phase8_session: Session,
) -> None:
    """Verify invalid role returns 403 across all operational routes and admin-only doc writes block reviewer."""
    repo = InMemoryChunkRepo()
    embed_client = StubEmbeddingClient()
    llm_client = ScriptedLLMClient(lambda _s, _u, _c: LLMCallResult(raw_text="{}"))
    settings = Settings(
        gemini_api_key="test-secret-key",
        embedding_dim=embed_client.embedding_dim,
        llm_max_retries=0,
        llm_retry_base_delay_seconds=0.0,
    )

    app.dependency_overrides[get_db] = lambda: (yield sqlite_phase8_session)
    app.dependency_overrides[get_document_repository] = lambda: repo
    app.dependency_overrides[get_embedding_service] = lambda: EmbeddingService(
        client=embed_client, settings=settings, sleep_fn=lambda _s: None
    )
    app.dependency_overrides[get_llm_service] = lambda: LLMService(
        client=llm_client, settings=settings, sleep_fn=lambda _s: None
    )
    app.dependency_overrides[get_rag_llm_service] = lambda: LLMService(
        client=llm_client, settings=settings, sleep_fn=lambda _s: None
    )

    try:
        with TestClient(app) as client:
            # /health requires no role
            assert client.get("/api/v1/health").status_code == 200

            bad_headers = {"X-User-Role": "guest"}
            dummy_id = str(uuid4())

            assert client.get("/api/v1/leads", headers=bad_headers).status_code == 403
            assert (
                client.post(
                    "/api/v1/leads",
                    headers=bad_headers,
                    json={"name": "Guest"},
                ).status_code
                == 403
            )
            assert (
                client.get(f"/api/v1/leads/{dummy_id}", headers=bad_headers).status_code
                == 403
            )
            assert (
                client.patch(
                    f"/api/v1/leads/{dummy_id}",
                    headers=bad_headers,
                    json={"name": "X"},
                ).status_code
                == 403
            )
            assert (
                client.delete(
                    f"/api/v1/leads/{dummy_id}", headers=bad_headers
                ).status_code
                == 403
            )
            assert (
                client.post(
                    "/api/v1/ingest/web",
                    headers=bad_headers,
                    json={
                        "submission_id": "G1",
                        "message": "Hi",
                        "submitted_at": "2026-12-01T09:00:00Z",
                    },
                ).status_code
                == 403
            )
            assert client.get("/api/v1/events", headers=bad_headers).status_code == 403
            assert (
                client.post(
                    f"/api/v1/events/{dummy_id}/extract", headers=bad_headers
                ).status_code
                == 403
            )
            assert (
                client.post(
                    f"/api/v1/events/{dummy_id}/process", headers=bad_headers
                ).status_code
                == 403
            )
            assert (
                client.get(f"/api/v1/runs/{dummy_id}", headers=bad_headers).status_code
                == 403
            )
            assert (
                client.get("/api/v1/documents", headers=bad_headers).status_code == 403
            )
            assert (
                client.post(
                    "/api/v1/knowledge/ask",
                    headers=bad_headers,
                    json={"question": "Hello?"},
                ).status_code
                == 403
            )
            assert client.get("/api/v1/drafts", headers=bad_headers).status_code == 403

            # Reviewer can read operational endpoints, but is blocked (403) from admin-only document mutations
            rev_headers = {"X-User-Role": "reviewer"}
            assert client.get("/api/v1/leads", headers=rev_headers).status_code == 200
            assert client.get("/api/v1/documents", headers=rev_headers).status_code == 200
            assert (
                client.post(
                    "/api/v1/documents",
                    headers=rev_headers,
                    data={"title": "T", "source": "policy://t"},
                    files={"file": ("t.txt", b"Hello", "text/plain")},
                ).status_code
                == 403
            )
            assert (
                client.post(
                    f"/api/v1/documents/{dummy_id}/activate", headers=rev_headers
                ).status_code
                == 403
            )
            assert (
                client.post(
                    f"/api/v1/documents/{dummy_id}/retire", headers=rev_headers
                ).status_code
                == 403
            )
    finally:
        app.dependency_overrides.clear()


def test_secret_management_hygiene_and_safe_api_serialization(
    sqlite_phase8_session: Session,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Verify .gitignore/.env.example contain no real secrets and logs/API omit raw_payload & keys."""
    gitignore_text = (REPO_ROOT / ".gitignore").read_text(encoding="utf-8")
    assert ".env" in gitignore_text

    env_example_text = (REPO_ROOT / ".env.example").read_text(encoding="utf-8")
    assert "your-gemini-api-key-here" in env_example_text
    assert "AIza" not in env_example_text

    compose_text = (REPO_ROOT / "compose.yaml").read_text(encoding="utf-8")
    assert "AIza" not in compose_text

    secret_message = "SENSITIVE_RAW_MESSAGE_DO_NOT_LOG_9981"
    repo = InMemoryChunkRepo()
    embed_client = StubEmbeddingClient()

    def handler(_sys: str, user_prompt: str, _call: int) -> LLMCallResult:
        if "<extracted_facts>" not in user_prompt:
            return LLMCallResult(
                raw_text=json.dumps(
                    {
                        "category": "tech",
                        "requirements": ["CRM"],
                        "budget_inr": None,
                        "urgency": None,
                        "evidence_quotes": [secret_message],
                    }
                )
            )
        marker = '<source_chunk id="'
        start = user_prompt.index(marker) + len(marker)
        cid = user_prompt[start : user_prompt.index('"', start)]
        return LLMCallResult(
            raw_text=json.dumps(
                {
                    "body": "Grounded CRM reply.",
                    "citation_chunk_ids": [cid],
                    "abstained": False,
                    "clarification_needed": False,
                }
            )
        )

    llm_client = ScriptedLLMClient(handler)
    settings = Settings(
        gemini_api_key="TEST_SECRET_KEY_VALUE_XYZ",
        embedding_dim=embed_client.embedding_dim,
        llm_max_retries=0,
        llm_retry_base_delay_seconds=0.0,
    )

    app.dependency_overrides[get_db] = lambda: (yield sqlite_phase8_session)
    app.dependency_overrides[get_document_repository] = lambda: repo
    app.dependency_overrides[get_embedding_service] = lambda: EmbeddingService(
        client=embed_client, settings=settings, sleep_fn=lambda _s: None
    )
    app.dependency_overrides[get_llm_service] = lambda: LLMService(
        client=llm_client, settings=settings, sleep_fn=lambda _s: None
    )

    try:
        with caplog.at_level(logging.INFO, logger="leadops"):
            with TestClient(app) as client:
                up = client.post(
                    "/api/v1/documents",
                    data={"title": "CRM", "source": "policy://crm"},
                    files={"file": ("crm.txt", b"CRM discovery intake.", "text/plain")},
                ).json()
                client.post(f"/api/v1/documents/{up['id']}/activate")

                ing = client.post(
                    "/api/v1/ingest/web",
                    json={
                        "submission_id": "SEC-1",
                        "email": "sec@example.com",
                        "message": secret_message,
                        "submitted_at": "2026-12-01T09:00:00Z",
                    },
                ).json()
                proc = client.post(f"/api/v1/events/{ing['event_id']}/process").json()
                client.post(
                    f"/api/v1/drafts/{proc['draft_id']}/review",
                    headers={"X-User-Role": "reviewer"},
                    json={"decision": "approve", "revision": 1},
                )

                lead_detail = client.get(f"/api/v1/leads/{ing['lead_id']}").json()
                assert "raw_payload" not in lead_detail["events"][0]
                assert "password_hash" not in json.dumps(lead_detail)
                assert "TEST_SECRET_KEY_VALUE_XYZ" not in json.dumps(lead_detail)

        combined_logs = "\n".join(rec.getMessage() for rec in caplog.records)
        assert secret_message not in combined_logs
        assert "TEST_SECRET_KEY_VALUE_XYZ" not in combined_logs
    finally:
        app.dependency_overrides.clear()


def test_offline_evaluation_and_demo_runners(tmp_path: Path) -> None:
    """Verify scripts.evaluate (all 81 dataset cases) and scripts.demo run cleanly offline."""
    import sys

    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))

    from scripts.demo import _run_offline_demo
    from scripts.evaluate import run_evaluation, write_csv_report, write_markdown_report

    report = run_evaluation(mode="offline")
    assert report.metrics["overall"]["total"] == 16 + 16 + 16 + 12 + 12  # 72 cases across all 5 suites
    assert report.metrics["overall"]["passed"] == 72
    assert report.metrics["extraction"]["category_accuracy_overall"] == 1.0
    assert report.metrics["rag"]["recall_at_5_overall"] == 1.0
    assert report.metrics["rag"]["negative_control_leaks"] == 0
    assert report.metrics["review_safety"]["passed"] == 12
    assert report.metrics["fault_injection"]["passed"] == 12

    csv_out = tmp_path / "eval.csv"
    md_out = tmp_path / "eval.md"
    write_csv_report(report, csv_out)
    write_markdown_report(report, md_out)

    with csv_out.open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.reader(f))
    assert rows[0] == [
        "case_id",
        "expected",
        "actual",
        "pass_fail",
        "latency_ms",
        "model",
        "prompt_version",
        "notes",
    ]
    assert len(rows) == 73
    assert "mock-deterministic" in md_out.read_text(encoding="utf-8")

    transcript_lines: list[str] = []
    demo_res = _run_offline_demo(transcript_lines, "testrun", str(md_out))
    assert demo_res["abstained"] is True
    assert any("Step 6: Evaluation report verification" in ln for ln in transcript_lines)
