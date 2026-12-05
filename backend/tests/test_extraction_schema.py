import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from app.ai.prompts import build_extraction_user_prompt
from app.ai.qualification import compute_qualification
from app.schemas.extraction import LeadExtractionPayload

DATASET_PATH = (
    Path(__file__).resolve().parents[2] / "test datasets" / "extraction_cases.jsonl"
)


def test_extraction_schema_accepts_all_dataset_shapes() -> None:
    cases = [
        json.loads(line)
        for line in DATASET_PATH.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(cases) == 16

    for case in cases:
        message = case["message"]
        expected = case["expected"]
        quote = message[:25] if message else ""
        payload = LeadExtractionPayload.model_validate(
            {
                "category": expected["category"],
                "requirements": expected["requirements"],
                "budget_inr": expected["budget_inr"],
                "urgency": expected["urgency"],
                "evidence_quotes": [quote] if expected["requirements"] else [],
            },
            context={"source_message": message},
        )
        assert payload.category == expected["category"]
        assert payload.requirements == expected["requirements"]
        assert payload.budget_inr == expected["budget_inr"]
        assert payload.urgency == expected["urgency"]


def test_missing_information_allows_nulls_and_empty_requirements() -> None:
    message = "Hello, can someone contact me?"
    payload = LeadExtractionPayload.model_validate(
        {
            "category": "unknown",
            "requirements": [],
            "budget_inr": None,
            "urgency": None,
            "evidence_quotes": [],
        },
        context={"source_message": message},
    )
    assert payload.category == "unknown"
    assert payload.requirements == []
    assert payload.budget_inr is None
    assert payload.urgency is None
    assert payload.evidence_quotes == []


def test_rejects_non_verbatim_or_empty_evidence_quotes() -> None:
    source_message = "Need CRM automation for 100 leads per week."

    # Hallucinated quote not present in source message
    with pytest.raises(ValidationError):
        LeadExtractionPayload.model_validate(
            {
                "category": "tech",
                "requirements": ["CRM automation"],
                "budget_inr": None,
                "urgency": None,
                "evidence_quotes": ["CRM automation for 200 leads"],
            },
            context={"source_message": source_message},
        )

    # Case mismatch fails strict verbatim substring check
    with pytest.raises(ValidationError):
        LeadExtractionPayload.model_validate(
            {
                "category": "tech",
                "requirements": ["CRM automation"],
                "budget_inr": None,
                "urgency": None,
                "evidence_quotes": ["need crm automation"],
            },
            context={"source_message": source_message},
        )

    # Blank quote rejected
    with pytest.raises(ValidationError):
        LeadExtractionPayload.model_validate(
            {
                "category": "tech",
                "requirements": ["CRM automation"],
                "budget_inr": None,
                "urgency": None,
                "evidence_quotes": ["   "],
            },
            context={"source_message": source_message},
        )


@pytest.mark.parametrize(
    "bad_payload",
    [
        {"category": "invalid_cat", "requirements": []},
        {"category": "tech", "requirements": [], "urgency": "asap"},
        {"category": "tech", "requirements": [], "budget_inr": -100},
        {"category": "tech", "requirements": [], "budget_inr": 25000.5},
        {"category": "tech", "requirements": [], "budget_inr": True},
        {"category": "tech", "requirements": [f"req-{i}" for i in range(11)]},
        {"category": "tech", "requirements": [], "unexpected_field": "nope"},
        {"category": "tech", "requirements": "not-a-list"},
    ],
)
def test_rejects_invalid_extraction_fields(bad_payload: dict) -> None:
    with pytest.raises(ValidationError):
        LeadExtractionPayload.model_validate(
            bad_payload,
            context={"source_message": "Need CRM automation."},
        )


def test_deterministic_qualification_policy() -> None:
    ready_payload = LeadExtractionPayload(
        category="tech",
        requirements=["CRM automation"],
        budget_inr=None,
        urgency=None,
        evidence_quotes=[],
    )
    assert compute_qualification(ready_payload, has_valid_contact=True) == "ready"
    assert compute_qualification(ready_payload, has_valid_contact=False) == "needs_info"

    unknown_payload = LeadExtractionPayload(
        category="unknown",
        requirements=[],
        budget_inr=None,
        urgency=None,
        evidence_quotes=[],
    )
    assert compute_qualification(unknown_payload, has_valid_contact=True) == "needs_info"

    empty_req_payload = LeadExtractionPayload(
        category="growth",
        requirements=[],
        budget_inr=None,
        urgency=None,
        evidence_quotes=[],
    )
    assert compute_qualification(empty_req_payload, has_valid_contact=True) == "needs_info"

    out_of_scope_payload = LeadExtractionPayload(
        category="other",
        requirements=["pizza delivery"],
        budget_inr=None,
        urgency=None,
        evidence_quotes=[],
    )
    assert compute_qualification(out_of_scope_payload, has_valid_contact=True) == "out_of_scope"
    assert compute_qualification(out_of_scope_payload, has_valid_contact=False) == "out_of_scope"


def test_build_extraction_user_prompt_wraps_message_and_bounds_length() -> None:
    prompt = build_extraction_user_prompt("  Need CRM integration.  ", max_chars=50)
    assert "<lead_message>\nNeed CRM integration.\n</lead_message>" in prompt

    truncated = build_extraction_user_prompt("A" * 100, max_chars=20)
    assert "<lead_message>\n" + ("A" * 20) + "\n</lead_message>" in truncated
