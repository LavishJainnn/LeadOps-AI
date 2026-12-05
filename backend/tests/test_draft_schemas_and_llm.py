import json
import logging
from typing import Any
from uuid import uuid4

import pytest
from pydantic import ValidationError

from app.ai.client import LLMCallResult, LLMNonRetryableError, LLMTransientError
from app.ai.llm_service import LLMService
from app.ai.prompts import build_draft_user_prompt
from app.config import Settings
from app.schemas.draft import DraftGenerationPayload, DraftReviewRequest
from app.schemas.extraction import StoredLeadExtraction


class StubDraftLLMClient:
    """Deterministic stub implementing StructuredLLMClient for draft generation tests."""

    def __init__(self, outcomes: list[Any], model: str = "gemini-3.8-flash") -> None:
        self.outcomes = list(outcomes)
        self.model = model
        self.calls = 0
        self.prompts: list[str] = []

    def generate_structured_json(
        self,
        *,
        system_instruction: str,
        user_prompt: str,
        response_schema: type,
    ) -> LLMCallResult:
        self.calls += 1
        self.prompts.append(user_prompt)
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


def _settings(**overrides: Any) -> Settings:
    defaults: dict[str, Any] = {
        "gemini_api_key": "secret-draft-key-never-logged",
        "llm_model": "gemini-3.8-flash",
        "llm_max_retries": 2,
        "llm_retry_base_delay_seconds": 0.0,
    }
    defaults.update(overrides)
    return Settings(**defaults)


def _sample_extraction(**overrides: Any) -> StoredLeadExtraction:
    data: dict[str, Any] = {
        "category": "tech",
        "requirements": ["CRM automation"],
        "budget_inr": None,
        "urgency": None,
        "evidence_quotes": ["Need CRM automation."],
        "qualification": "ready",
    }
    data.update(overrides)
    return StoredLeadExtraction.model_validate(data)


def test_draft_generation_payload_and_review_request_validation() -> None:
    payload = DraftGenerationPayload(
        body="  Thank you for your enquiry about CRM discovery.  ",
        citation_chunk_ids=["chunk-1"],
        abstained=False,
        clarification_needed=False,
    )
    assert payload.body == "Thank you for your enquiry about CRM discovery."

    with pytest.raises(ValidationError):
        DraftGenerationPayload(
            body="   ",
            citation_chunk_ids=[],
            abstained=True,
            clarification_needed=True,
        )

    with pytest.raises(ValidationError):
        DraftGenerationPayload(
            body="x" * 4001,
            citation_chunk_ids=[],
            abstained=True,
            clarification_needed=False,
        )

    # Valid approve, edit_approve, reject
    assert DraftReviewRequest(decision="approve", revision=1).decision == "approve"
    edit_req = DraftReviewRequest(
        decision="edit_approve",
        revision=1,
        edited_body="  Updated reply text.  ",
    )
    assert edit_req.edited_body == "Updated reply text."
    rej_req = DraftReviewRequest(
        decision="reject",
        revision=1,
        reason="  Unverified claim  ",
    )
    assert rej_req.reason == "Unverified claim"

    # Reject without reason (H03) -> ValidationError
    with pytest.raises(ValidationError):
        DraftReviewRequest(decision="reject", revision=1, reason="   ")

    # edit_approve without edited_body -> ValidationError
    with pytest.raises(ValidationError):
        DraftReviewRequest(decision="edit_approve", revision=1, edited_body=" ")

    # approve with edited_body -> ValidationError
    with pytest.raises(ValidationError):
        DraftReviewRequest(decision="approve", revision=1, edited_body="Not allowed")

    # revision < 1 -> ValidationError
    with pytest.raises(ValidationError):
        DraftReviewRequest(decision="approve", revision=0)


def test_build_draft_user_prompt_bounds_length_and_excludes_pii() -> None:
    prompt = build_draft_user_prompt(
        message="  Need CRM automation for 100 leads.  ",
        category="tech",
        requirements=["CRM automation"],
        budget_inr=50000,
        urgency="normal",
        qualification="ready",
        context_xml="<source_chunks></source_chunks>",
        max_chars=20,
    )
    assert "<lead_message>\nNeed CRM automation \n</lead_message>" in prompt
    assert "category: tech" in prompt
    assert "qualification: ready" in prompt
    assert "budget_inr: 50000" in prompt


def test_llm_service_generate_lead_draft_validates_citations_and_retries(
    caplog: pytest.LogCaptureFixture,
) -> None:
    c1_id = str(uuid4())
    unknown_id = str(uuid4())
    secret_msg = "CONFIDENTIAL_DRAFT_BODY_SECRET"

    sleeps: list[float] = []
    stub = StubDraftLLMClient(
        [
            LLMTransientError("PROVIDER_TIMEOUT", "timeout"),
            LLMCallResult(
                raw_text=json.dumps(
                    {
                        "body": "CRM discovery covers lead intake and handoff.",
                        "citation_chunk_ids": [c1_id, c1_id],
                        "abstained": False,
                        "clarification_needed": False,
                    }
                ),
                input_tokens=50,
                output_tokens=25,
            ),
        ]
    )
    service = LLMService(
        client=stub,
        settings=_settings(),
        sleep_fn=sleeps.append,
        random_fn=lambda: 0.0,
    )

    with caplog.at_level(logging.INFO, logger="leadops.ai"):
        result = service.generate_lead_draft(
            message=secret_msg,
            extraction=_sample_extraction(),
            context_xml=f'<source_chunks><source_chunk id="{c1_id}">CRM discovery</source_chunk></source_chunks>',
            allowed_chunk_ids={c1_id},
        )

    assert result.attempts == 2
    assert len(sleeps) == 1
    assert result.citation_chunk_ids == [c1_id]
    assert result.abstained is False
    combined_logs = "\n".join(rec.getMessage() for rec in caplog.records)
    assert secret_msg not in combined_logs
    assert "secret-draft-key-never-logged" not in combined_logs

    # Hallucinated chunk ID rejected (F05)
    bad_cit = StubDraftLLMClient(
        [
            LLMCallResult(
                raw_text=json.dumps(
                    {
                        "body": "Fake citation reply.",
                        "citation_chunk_ids": [unknown_id],
                        "abstained": False,
                        "clarification_needed": False,
                    }
                )
            )
        ]
    )
    with pytest.raises(LLMNonRetryableError) as cit_exc:
        LLMService(client=bad_cit, settings=_settings()).generate_lead_draft(
            message="Need CRM.",
            extraction=_sample_extraction(),
            context_xml="<source_chunks></source_chunks>",
            allowed_chunk_ids={c1_id},
        )
    assert cit_exc.value.code == "INVALID_CITATION_ID"

    # Non-abstaining draft without citations rejected
    ungrounded = StubDraftLLMClient(
        [
            LLMCallResult(
                raw_text=json.dumps(
                    {
                        "body": "Guaranteed 100% conversion.",
                        "citation_chunk_ids": [],
                        "abstained": False,
                        "clarification_needed": False,
                    }
                )
            )
        ]
    )
    with pytest.raises(LLMNonRetryableError) as ug_exc:
        LLMService(client=ungrounded, settings=_settings()).generate_lead_draft(
            message="Need CRM.",
            extraction=_sample_extraction(),
            context_xml="<source_chunks></source_chunks>",
            allowed_chunk_ids={c1_id},
        )
    assert ug_exc.value.code == "INVALID_GROUNDING"
