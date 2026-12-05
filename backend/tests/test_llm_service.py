import json
import logging
from types import SimpleNamespace
from typing import Any

from google.genai.errors import APIError
import httpx
import pytest

from app.ai.client import (
    GeminiClient,
    LLMCallResult,
    LLMNonRetryableError,
    LLMTransientError,
)
from app.ai.llm_service import LLMService
from app.config import Settings


class StubClient:
    """Deterministic stub implementing StructuredLLMClient for retry/validation tests."""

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
        "gemini_api_key": "test-key-never-logged",
        "llm_model": "gemini-3.8-flash",
        "llm_max_retries": 2,
        "llm_retry_base_delay_seconds": 0.1,
    }
    defaults.update(overrides)
    return Settings(**defaults)


def test_gemini_client_requires_api_key_when_no_sdk_client() -> None:
    client = GeminiClient(api_key="", model="gemini-3.8-flash")
    with pytest.raises(LLMNonRetryableError) as exc_info:
        client.generate_structured_json(
            system_instruction="sys",
            user_prompt="usr",
            response_schema=object,  # type: ignore[arg-type]
        )
    assert exc_info.value.code == "PROVIDER_NOT_CONFIGURED"
    assert exc_info.value.retryable is False


@pytest.mark.parametrize(
    ("status_code", "expected_cls", "expected_code"),
    [
        (401, LLMNonRetryableError, "PROVIDER_AUTH_ERROR"),
        (403, LLMNonRetryableError, "PROVIDER_AUTH_ERROR"),
        (400, LLMNonRetryableError, "PROVIDER_BAD_REQUEST"),
        (429, LLMTransientError, "PROVIDER_RATE_LIMITED"),
        (408, LLMTransientError, "PROVIDER_TIMEOUT"),
        (504, LLMTransientError, "PROVIDER_TIMEOUT"),
        (503, LLMTransientError, "PROVIDER_UNAVAILABLE"),
    ],
)
def test_gemini_client_classifies_api_errors(
    status_code: int, expected_cls: type[Exception], expected_code: str
) -> None:
    class FakeModels:
        def generate_content(self, **_kwargs: Any) -> Any:
            raise APIError(code=status_code, response_json={"error": {"message": "secret upstream detail"}})

    fake_sdk = SimpleNamespace(models=FakeModels())
    client = GeminiClient(api_key="k", model="gemini-3.8-flash", sdk_client=fake_sdk)

    with pytest.raises(expected_cls) as exc_info:
        client.generate_structured_json(
            system_instruction="sys",
            user_prompt="usr",
            response_schema=object,  # type: ignore[arg-type]
        )
    assert exc_info.value.code == expected_code  # type: ignore[attr-defined]
    assert "secret upstream detail" not in str(exc_info.value)


def test_gemini_client_classifies_timeouts_and_refusals() -> None:
    class TimeoutModels:
        def generate_content(self, **_kwargs: Any) -> Any:
            raise httpx.ReadTimeout("timed out")

    client_timeout = GeminiClient(
        api_key="k",
        model="gemini-3.8-flash",
        sdk_client=SimpleNamespace(models=TimeoutModels()),
    )
    with pytest.raises(LLMTransientError) as timeout_exc:
        client_timeout.generate_structured_json(
            system_instruction="sys",
            user_prompt="usr",
            response_schema=object,  # type: ignore[arg-type]
        )
    assert timeout_exc.value.code == "PROVIDER_TIMEOUT"

    class RefusalModels:
        def generate_content(self, **_kwargs: Any) -> Any:
            return SimpleNamespace(
                text="",
                candidates=[SimpleNamespace(finish_reason="SAFETY")],
                prompt_feedback=None,
                usage_metadata=None,
            )

    client_refusal = GeminiClient(
        api_key="k",
        model="gemini-3.8-flash",
        sdk_client=SimpleNamespace(models=RefusalModels()),
    )
    with pytest.raises(LLMNonRetryableError) as refusal_exc:
        client_refusal.generate_structured_json(
            system_instruction="sys",
            user_prompt="usr",
            response_schema=object,  # type: ignore[arg-type]
        )
    assert refusal_exc.value.code == "MODEL_REFUSAL"


def test_llm_service_retries_transient_timeout_then_succeeds() -> None:
    sleeps: list[float] = []
    valid_json = json.dumps(
        {
            "category": "tech",
            "requirements": ["CRM automation"],
            "budget_inr": None,
            "urgency": None,
            "evidence_quotes": ["Need CRM automation"],
        }
    )
    stub = StubClient(
        [
            LLMTransientError("PROVIDER_TIMEOUT", "timeout"),
            LLMCallResult(raw_text=valid_json, input_tokens=40, output_tokens=20),
        ]
    )
    service = LLMService(
        client=stub,
        settings=_settings(),
        sleep_fn=sleeps.append,
        random_fn=lambda: 0.0,
    )

    result = service.extract_lead_requirements("Need CRM automation for 100 leads.")
    assert stub.calls == 2
    assert len(sleeps) == 1
    assert result.attempts == 2
    assert result.extraction.category == "tech"
    assert result.input_tokens == 40
    assert result.output_tokens == 20


def test_llm_service_exhausts_429_retries_and_raises_transient() -> None:
    sleeps: list[float] = []
    stub = StubClient(
        [
            LLMTransientError("PROVIDER_RATE_LIMITED", "429"),
            LLMTransientError("PROVIDER_RATE_LIMITED", "429"),
            LLMTransientError("PROVIDER_RATE_LIMITED", "429"),
        ]
    )
    service = LLMService(
        client=stub,
        settings=_settings(llm_max_retries=2),
        sleep_fn=sleeps.append,
        random_fn=lambda: 0.0,
    )

    with pytest.raises(LLMTransientError) as exc_info:
        service.extract_lead_requirements("Need CRM automation.")
    assert exc_info.value.code == "PROVIDER_RATE_LIMITED"
    assert stub.calls == 3
    assert len(sleeps) == 2


def test_llm_service_does_not_retry_auth_or_refusal_errors() -> None:
    sleeps: list[float] = []
    auth_stub = StubClient([LLMNonRetryableError("PROVIDER_AUTH_ERROR", "401")])
    auth_service = LLMService(client=auth_stub, settings=_settings(), sleep_fn=sleeps.append)

    with pytest.raises(LLMNonRetryableError) as auth_exc:
        auth_service.extract_lead_requirements("Need CRM.")
    assert auth_exc.value.code == "PROVIDER_AUTH_ERROR"
    assert auth_stub.calls == 1
    assert sleeps == []

    refusal_stub = StubClient([LLMCallResult(raw_text=json.dumps({"refusal": "Cannot comply"}))])
    refusal_service = LLMService(client=refusal_stub, settings=_settings(), sleep_fn=sleeps.append)

    with pytest.raises(LLMNonRetryableError) as refusal_exc:
        refusal_service.extract_lead_requirements("Need CRM.")
    assert refusal_exc.value.code == "MODEL_REFUSAL"
    assert refusal_stub.calls == 1
    assert sleeps == []


@pytest.mark.parametrize(
    "bad_raw_text",
    [
        "not json at all {",
        json.dumps(["a", "list"]),
        json.dumps({"category": "tech"}),  # incomplete/missing or wrong types below
        json.dumps(
            {
                "category": "tech",
                "requirements": ["CRM"],
                "budget_inr": "not-a-number",
                "urgency": "immediately",
                "evidence_quotes": [],
            }
        ),
        json.dumps(
            {
                "category": "tech",
                "requirements": ["CRM"],
                "budget_inr": None,
                "urgency": None,
                "evidence_quotes": ["Hallucinated quote not in input"],
            }
        ),
        json.dumps(
            {
                "category": "tech",
                "requirements": ["CRM"],
                "budget_inr": None,
                "urgency": None,
                "evidence_quotes": [],
                "extra_key": "forbidden",
            }
        ),
    ],
)
def test_llm_service_rejects_incorrect_model_outputs_without_retry(bad_raw_text: str) -> None:
    if bad_raw_text == json.dumps({"category": "tech"}):
        # Missing keys use defaults; make this explicitly invalid by setting invalid category
        bad_raw_text = json.dumps({"category": "unknown_bad_category", "requirements": []})

    sleeps: list[float] = []
    stub = StubClient([LLMCallResult(raw_text=bad_raw_text)])
    service = LLMService(client=stub, settings=_settings(), sleep_fn=sleeps.append)

    with pytest.raises(LLMNonRetryableError) as exc_info:
        service.extract_lead_requirements("Need CRM automation.")
    assert exc_info.value.code == "INVALID_EXTRACTION_SCHEMA"
    assert stub.calls == 1
    assert sleeps == []


def test_llm_service_logs_do_not_expose_raw_message_or_api_key(
    caplog: pytest.LogCaptureFixture,
) -> None:
    secret_message = "CONFIDENTIAL_LEAD_BODY_TOKEN_XYZ"
    valid_json = json.dumps(
        {
            "category": "tech",
            "requirements": ["CRM"],
            "budget_inr": None,
            "urgency": None,
            "evidence_quotes": ["CONFIDENTIAL_LEAD_BODY_TOKEN_XYZ"],
        }
    )
    stub = StubClient([LLMCallResult(raw_text=valid_json, input_tokens=10, output_tokens=10)])
    service = LLMService(client=stub, settings=_settings())

    with caplog.at_level(logging.INFO, logger="leadops.ai"):
        service.extract_lead_requirements(secret_message)

    combined_logs = "\n".join(rec.getMessage() for rec in caplog.records)
    assert secret_message not in combined_logs
    assert "test-key-never-logged" not in combined_logs
    assert "prompt_version=extract-v1" in combined_logs
