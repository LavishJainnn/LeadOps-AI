"""Replay synthetic multi-channel fixtures (channel_cases.jsonl) in order.

Usage (from repo root):
    .\\backend\\.venv\\Scripts\\python.exe -m scripts.replay --base-url http://127.0.0.1:8000
    .\\backend\\.venv\\Scripts\\python.exe -m scripts.replay --offline
"""

import argparse
from dataclasses import dataclass
import time
from typing import Any

import httpx

from scripts import ensure_backend_on_path, load_jsonl

ensure_backend_on_path()


@dataclass(frozen=True)
class ReplayCaseOutcome:
    """Single channel replay result for evaluation and CLI reporting."""

    case_id: str
    channel: str
    expected_status: int
    actual_status: int
    passed: bool
    latency_ms: int
    lead_ref: str | None
    lead_id: str | None
    duplicate: bool | None
    identity_conflict: bool | None
    notes: str = ""


def replay_channel_cases(
    *,
    requester: Any,
    cases: list[dict[str, Any]] | None = None,
    role: str = "admin",
) -> list[ReplayCaseOutcome]:
    """Replay channel_cases.jsonl in file order and verify status, duplicate, conflict, and L1..L5 aliases."""
    fixture_cases = cases if cases is not None else load_jsonl("channel_cases.jsonl")
    lead_aliases: dict[str, str] = {}
    outcomes: list[ReplayCaseOutcome] = []

    for case in fixture_cases:
        case_id = case["case_id"]
        channel = case["channel"]
        payload = case["payload"]
        expected = case["expected"]

        start = time.monotonic()
        resp = requester.post(
            f"/api/v1/ingest/{channel}",
            json=payload,
            headers={"X-User-Role": role},
        )
        latency_ms = max(0, int((time.monotonic() - start) * 1000))

        actual_status = resp.status_code
        passed = actual_status == expected["status"]
        notes: list[str] = []
        actual_lead_id: str | None = None
        actual_duplicate: bool | None = None
        actual_conflict: bool | None = None

        if not passed:
            notes.append(f"expected status {expected['status']} got {actual_status}")

        if passed and expected["status"] in (200, 201):
            body = resp.json()
            actual_lead_id = body.get("lead_id")
            actual_duplicate = body.get("duplicate")
            actual_conflict = body.get("identity_conflict")

            if actual_duplicate is not expected["duplicate"]:
                passed = False
                notes.append(
                    f"duplicate expected={expected['duplicate']} actual={actual_duplicate}"
                )
            if actual_conflict is not expected["identity_conflict"]:
                passed = False
                notes.append(
                    f"identity_conflict expected={expected['identity_conflict']} actual={actual_conflict}"
                )

            expected_ref = expected["lead_ref"]
            if expected_ref is None:
                if actual_lead_id is not None:
                    passed = False
                    notes.append(f"expected null lead_id got {actual_lead_id}")
            else:
                if actual_lead_id is None:
                    passed = False
                    notes.append("expected non-null lead_id got null")
                elif expected_ref in lead_aliases:
                    if actual_lead_id != lead_aliases[expected_ref]:
                        passed = False
                        notes.append(
                            f"lead_ref {expected_ref} mapped to {actual_lead_id}, expected {lead_aliases[expected_ref]}"
                        )
                else:
                    if actual_lead_id in lead_aliases.values():
                        passed = False
                        notes.append(
                            f"lead_ref {expected_ref} collided with another alias lead_id {actual_lead_id}"
                        )
                    else:
                        lead_aliases[expected_ref] = actual_lead_id

        outcomes.append(
            ReplayCaseOutcome(
                case_id=case_id,
                channel=channel,
                expected_status=expected["status"],
                actual_status=actual_status,
                passed=passed,
                latency_ms=latency_ms,
                lead_ref=expected.get("lead_ref"),
                lead_id=actual_lead_id,
                duplicate=actual_duplicate,
                identity_conflict=actual_conflict,
                notes="; ".join(notes),
            )
        )

    return outcomes


def _run_offline_replay() -> list[ReplayCaseOutcome]:
    from fastapi.testclient import TestClient
    from sqlalchemy import create_engine
    from sqlalchemy.orm import sessionmaker
    from sqlalchemy.pool import StaticPool

    from app.db import get_db
    from app.main import app
    from app.models.draft import Draft
    from app.models.event import Event
    from app.models.lead import Lead
    from app.models.review import Review
    from app.models.run import Run
    from app.models.user import User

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
        Run.__table__,
        Draft.__table__,
        Review.__table__,
    ]:
        table.create(bind=sqlite_engine)

    TestingSession = sessionmaker(
        bind=sqlite_engine, autoflush=False, autocommit=False, expire_on_commit=False
    )
    session = TestingSession()
    app.dependency_overrides[get_db] = lambda: (yield session)
    try:
        with TestClient(app) as client:
            return replay_channel_cases(requester=client)
    finally:
        app.dependency_overrides.clear()
        session.close()
        sqlite_engine.dispose()


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Replay channel_cases.jsonl against LeadOps AI."
    )
    parser.add_argument(
        "--base-url",
        default="http://127.0.0.1:8000",
        help="Target API base URL when running against a live server.",
    )
    parser.add_argument(
        "--offline",
        action="store_true",
        help="Run replay in-memory via FastAPI TestClient + SQLite without a live server.",
    )
    args = parser.parse_args()

    if args.offline:
        outcomes = _run_offline_replay()
    else:
        with httpx.Client(
            base_url=args.base_url.rstrip("/"), timeout=20.0, trust_env=False
        ) as client:
            outcomes = replay_channel_cases(requester=client)

    passed_count = sum(1 for o in outcomes if o.passed)
    for o in outcomes:
        status_label = "PASS" if o.passed else "FAIL"
        print(
            f"[{status_label}] {o.case_id} ({o.channel}) -> HTTP {o.actual_status} "
            f"(expected {o.expected_status}) lead_ref={o.lead_ref} dup={o.duplicate} "
            f"conflict={o.identity_conflict} {o.latency_ms}ms"
            + (f" | {o.notes}" if o.notes else "")
        )

    print(f"\nReplay summary: {passed_count}/{len(outcomes)} passed.")
    return 0 if passed_count == len(outcomes) else 1


if __name__ == "__main__":
    raise SystemExit(main())
