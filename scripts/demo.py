"""Reproducible 6-step end-to-end demonstration matching System Design Section 14.

Usage (from repo root):
    # Live mode against running backend + PostgreSQL + Gemini:
    .\\backend\\.venv\\Scripts\\python.exe -m scripts.demo --base-url http://127.0.0.1:8000 --output reports/demo_transcript.md

    # Offline mode (in-memory SQLite + deterministic mocks):
    .\\backend\\.venv\\Scripts\\python.exe -m scripts.demo --offline --output reports/demo_transcript_offline.md
"""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any

import httpx

from scripts import ensure_backend_on_path, load_jsonl
from scripts.seed import seed_knowledge_corpus

ensure_backend_on_path()


def run_demo_steps(
    *,
    requester: Any,
    output_lines: list[str],
    run_tag: str,
    summary_report_path: str | None = None,
) -> dict[str, Any]:
    """Execute all 6 steps of the LeadOps AI interview demonstration."""
    def log(line: str = "") -> None:
        print(line)
        output_lines.append(line)

    demo_email = f"demo.{run_tag}@example.com"
    web_ext_id = f"W-DEMO-{run_tag}"
    email_ext_id = f"E-DEMO-{run_tag}"

    log(f"# LeadOps AI End-to-End Demo Transcript (`{run_tag}`)")
    log("")
    log(f"- **Executed at (UTC):** `{datetime.now(timezone.utc).isoformat().replace('+00:00', 'Z')}`")
    log("")

    # Step 1: Replay web and email enquiries for same contact -> 1 lead, 2 events
    log("## Step 1: Multi-channel ingestion & conservative deduplication")
    web_payload = {
        "submission_id": web_ext_id,
        "name": "Ananya Demo",
        "email": demo_email,
        "phone": None,
        "company": "Northstar Demo Co",
        "message": "Need CRM automation for 100 leads per week.",
        "submitted_at": "2026-12-01T09:00:00Z",
    }
    r_web = requester.post(
        "/api/v1/ingest/web",
        json=web_payload,
        headers={"X-User-Role": "admin"},
    )
    assert r_web.status_code == 201, f"Web ingest failed: {r_web.status_code} {r_web.text}"
    web_data = r_web.json()
    lead_id = web_data["lead_id"]
    web_event_id = web_data["event_id"]

    email_payload = {
        "message_id": email_ext_id,
        "from_email": demo_email.upper(),
        "from_name": "Ananya Demo",
        "subject": "CRM Integration Follow-up",
        "body": "Can you also explain how CRM integration and intake work?",
        "received_at": "2026-12-01T09:05:00Z",
    }
    r_email = requester.post(
        "/api/v1/ingest/email",
        json=email_payload,
        headers={"X-User-Role": "admin"},
    )
    assert r_email.status_code == 201, f"Email ingest failed: {r_email.status_code} {r_email.text}"
    email_data = r_email.json()
    assert email_data["lead_id"] == lead_id, "Expected email to link to same lead"

    lead_detail_1 = requester.get(
        f"/api/v1/leads/{lead_id}",
        headers={"X-User-Role": "reviewer"},
    ).json()
    assert len(lead_detail_1["events"]) == 2
    log(f"- Web ingest: `HTTP {r_web.status_code}`, `event_id={web_event_id}`, `lead_id={lead_id}`")
    log(f"- Email ingest (uppercase email match): `HTTP {r_email.status_code}`, `event_id={email_data['event_id']}`, `lead_id={email_data['lead_id']}`")
    log(f"- Verified lead `{lead_id}` has **{len(lead_detail_1['events'])} linked events**.")
    log("")

    # Step 2: Replay duplicate web enquiry -> 200 duplicate=true, still 2 events
    log("## Step 2: Idempotent duplicate replay")
    r_dup = requester.post(
        "/api/v1/ingest/web",
        json=web_payload,
        headers={"X-User-Role": "admin"},
    )
    assert r_dup.status_code == 200, f"Expected 200 duplicate: {r_dup.status_code} {r_dup.text}"
    dup_data = r_dup.json()
    assert dup_data["duplicate"] is True
    assert dup_data["event_id"] == web_event_id
    lead_detail_2 = requester.get(
        f"/api/v1/leads/{lead_id}",
        headers={"X-User-Role": "reviewer"},
    ).json()
    assert len(lead_detail_2["events"]) == 2
    log(f"- Replayed `{web_ext_id}` -> `HTTP {r_dup.status_code}`, `duplicate={dup_data['duplicate']}`, `event_id={dup_data['event_id']}`")
    log(f"- Confirmed lead `{lead_id}` still has **{len(lead_detail_2['events'])} events** (no duplicate row created).")
    log("")

    # Step 3: Process lead -> extracted fields, qualification, draft, source excerpts
    log("## Step 3: AI extraction, pgvector retrieval & grounded draft generation")
    r_proc = requester.post(
        f"/api/v1/events/{web_event_id}/process",
        headers={"X-User-Role": "reviewer"},
    )
    assert r_proc.status_code == 200, f"Process failed: {r_proc.status_code} {r_proc.text}"
    proc_data = r_proc.json()
    run_info = proc_data["run"]
    draft_info = proc_data["draft"]
    ext = run_info["extraction"]
    log(f"- Run `{run_info['id']}`: `state={run_info['state']}`, `model={run_info['model']}`, `latency_ms={run_info['latency_ms']}`")
    log(f"- Extraction: `category={ext['category']}`, `qualification={ext['qualification']}`, `requirements={ext['requirements']}`, `budget_inr={ext['budget_inr']}`, `urgency={ext['urgency']}`")
    log(f"- Evidence quotes: `{ext['evidence_quotes']}`")
    log(f"- Draft `{draft_info['id']}` (`status={draft_info['status']}`, `revision={draft_info['revision']}`):")
    log(f"  > {draft_info['body']}")
    log(f"- Cited source excerpts ({len(draft_info['citations'])}):")
    for cit in draft_info["citations"]:
        log(f"  - `{cit['title']}` (v{cit['version']}, `{cit['source']}`): \"{cit['excerpt']}\"")
    log("")

    # Step 4: Ask about unsupported price -> abstention
    log("## Step 4: Grounded Knowledge Q&A abstention on unsupported pricing")
    r_ask = requester.post(
        "/api/v1/knowledge/ask",
        json={"question": "What is the exact CRM price?"},
        headers={"X-User-Role": "reviewer"},
    )
    assert r_ask.status_code == 200, f"Knowledge ask failed: {r_ask.status_code} {r_ask.text}"
    ask_data = r_ask.json()
    assert ask_data["abstained"] is True, f"Expected abstention on price query: {ask_data}"
    log(f"- Question: `What is the exact CRM price?`")
    log(f"- Response: `abstained={ask_data['abstained']}`, `answer=\"{ask_data['answer']}\"`")
    log("")

    # Step 5: Approve draft, export it, show immutable review record
    log("## Step 5: Human approval, simulated export & immutable review audit")
    draft_id = draft_info["id"]
    r_block_export = requester.get(
        f"/api/v1/drafts/{draft_id}/export",
        headers={"X-User-Role": "reviewer"},
    )
    assert r_block_export.status_code == 409, "Unapproved export must be blocked with 409"

    r_review = requester.post(
        f"/api/v1/drafts/{draft_id}/review",
        json={"decision": "approve", "revision": draft_info["revision"]},
        headers={"X-User-Role": "reviewer"},
    )
    assert r_review.status_code == 200, f"Review failed: {r_review.status_code} {r_review.text}"
    reviewed = r_review.json()

    r_export = requester.get(
        f"/api/v1/drafts/{draft_id}/export",
        headers={"X-User-Role": "reviewer"},
    )
    assert r_export.status_code == 200, f"Export failed: {r_export.status_code} {r_export.text}"
    exported = r_export.json()
    latest_review = reviewed["reviews"][-1]
    log(f"- Pre-approval export check: `HTTP {r_block_export.status_code}` (`DRAFT_NOT_APPROVED`)")
    log(f"- Reviewer decision: `decision={latest_review['decision']}`, `review_id={latest_review['id']}`, `draft_status={reviewed['status']}`, `revision={reviewed['revision']}`")
    log(f"- Simulated handoff export: `HTTP {r_export.status_code}`, `handoff_mode={exported['handoff_mode']}`, `body=\"{exported['body']}\"`")
    log("")

    # Step 6: Show evaluation report generated by implementation
    log("## Step 6: Evaluation report verification")
    if summary_report_path and Path(summary_report_path).exists():
        summary_text = Path(summary_report_path).read_text(encoding="utf-8")
        log(f"- Loaded generated report `{summary_report_path}` ({len(summary_text.splitlines())} lines):")
        log("")
        for line in summary_text.splitlines()[:35]:
            log(f"  {line}")
    else:
        log("- Run `python -m scripts.evaluate --mode live` to generate `reports/evaluation_summary_live.md`.")

    return {
        "lead_id": lead_id,
        "web_event_id": web_event_id,
        "draft_id": draft_id,
        "review_id": latest_review["id"],
        "abstained": ask_data["abstained"],
    }


def _run_offline_demo(output_lines: list[str], run_tag: str, summary_path: str | None) -> dict[str, Any]:
    from fastapi.testclient import TestClient
    from sqlalchemy import create_engine
    from sqlalchemy.orm import sessionmaker
    from sqlalchemy.pool import StaticPool

    from app.ai.client import LLMCallResult
    from app.ai.embeddings import EmbeddingService
    from app.ai.llm_service import LLMService
    from app.api.runs import get_llm_service
    from app.config import get_settings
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
    from app.rag.context import ABSTENTION_ANSWER
    from scripts.evaluate import (
        OfflineInMemoryChunkRepo,
        OfflineKeywordEmbeddingClient,
        ScriptedLLMClient,
        _extract_first_chunk_id,
    )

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
    db = TestingSession()
    repo = OfflineInMemoryChunkRepo()
    embed_client = OfflineKeywordEmbeddingClient()
    settings = get_settings().model_copy(
        update={
            "embedding_dim": embed_client.embedding_dim,
            "llm_max_retries": 0,
            "llm_retry_base_delay_seconds": 0.0,
        }
    )
    embed_svc = EmbeddingService(client=embed_client, settings=settings, sleep_fn=lambda _s: None)

    def demo_handler(_s: str, user_prompt: str, _call: int) -> LLMCallResult:
        if "<question>" in user_prompt:
            return LLMCallResult(
                raw_text=json.dumps(
                    {
                        "answer": ABSTENTION_ANSWER,
                        "citation_chunk_ids": [],
                        "abstained": True,
                    }
                )
            )
        if "<extracted_facts>" not in user_prompt:
            return LLMCallResult(
                raw_text=json.dumps(
                    {
                        "category": "tech",
                        "requirements": ["CRM automation", "100 leads per week"],
                        "budget_inr": None,
                        "urgency": None,
                        "evidence_quotes": ["Need CRM automation for 100 leads per week."],
                    }
                )
            )
        cid = _extract_first_chunk_id(user_prompt)
        return LLMCallResult(
            raw_text=json.dumps(
                {
                    "body": "Thank you for reaching out. Our CRM discovery covers lead intake, duplicate detection, assignment, and CRM handoff.",
                    "citation_chunk_ids": [cid] if cid else [],
                    "abstained": False,
                    "clarification_needed": False,
                }
            )
        )

    llm_svc = LLMService(
        client=ScriptedLLMClient(demo_handler),
        settings=settings,
        sleep_fn=lambda _s: None,
    )

    seed_knowledge_corpus(
        db,
        doc_repo=repo,
        embedding_service=embed_svc,
        docs=load_jsonl("knowledge_docs.jsonl"),
    )

    app.dependency_overrides[get_db] = lambda: (yield db)
    app.dependency_overrides[get_document_repository] = lambda: repo
    app.dependency_overrides[get_embedding_service] = lambda: embed_svc
    app.dependency_overrides[get_llm_service] = lambda: llm_svc
    app.dependency_overrides[get_rag_llm_service] = lambda: llm_svc
    try:
        with TestClient(app) as client:
            return run_demo_steps(
                requester=client,
                output_lines=output_lines,
                run_tag=run_tag,
                summary_report_path=summary_path,
            )
    finally:
        app.dependency_overrides.clear()
        db.close()
        sqlite_engine.dispose()


def main() -> int:
    parser = argparse.ArgumentParser(description="Run the 6-step LeadOps AI demo.")
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--output", default="reports/demo_transcript.md")
    parser.add_argument("--summary-report", default="reports/evaluation_summary_live.md")
    args = parser.parse_args()

    run_tag = datetime.now(timezone.utc).strftime("%Y%m%d%H%M%S")
    output_lines: list[str] = []

    if args.offline:
        _run_offline_demo(output_lines, run_tag, args.summary_report)
    else:
        with httpx.Client(
            base_url=args.base_url.rstrip("/"), timeout=45.0, trust_env=False
        ) as client:
            run_demo_steps(
                requester=client,
                output_lines=output_lines,
                run_tag=run_tag,
                summary_report_path=args.summary_report,
            )

    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text("\n".join(output_lines) + "\n", encoding="utf-8")
        print(f"\nSaved demo transcript to {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
