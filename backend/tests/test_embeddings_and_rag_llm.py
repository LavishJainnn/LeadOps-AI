import json
import logging
from types import SimpleNamespace
from typing import Any
from uuid import uuid4

from google.genai.errors import APIError
import httpx
import pytest

from app.ai.client import (
    GeminiEmbeddingClient,
    LLMCallResult,
    LLMNonRetryableError,
    LLMTransientError,
)
from app.ai.embeddings import EmbeddingService
from app.ai.llm_service import LLMService
from app.config import Settings
from app.rag.context import ABSTENTION_ANSWER, assemble_context
from app.schemas.rag import RetrievedChunk


class StubEmbeddingClient:
    """Deterministic stub implementing EmbeddingClient."""

    def __init__(self, outcomes: list[Any], *, model: str = "gemini-embedding-001", dim: int = 4) -> None:
        self.outcomes = list(outcomes)
        self.model = model
        self.embedding_dim = dim
        self.calls: list[tuple[list[str], str, str | None]] = []

    def embed_texts(
        self,
        texts: list[str],
        *,
        task_type: str,
        title: str | None = None,
    ) -> list[list[float]]:
        self.calls.append((list(texts), task_type, title))
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


class StubLLMClient:
    """Deterministic stub implementing StructuredLLMClient for RAG generation tests."""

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
        "gemini_api_key": "secret-embed-key-never-logged",
        "llm_model": "gemini-3.8-flash",
        "embedding_model": "gemini-embedding-001",
        "embedding_dim": 4,
        "embedding_batch_size": 2,
        "llm_max_retries": 2,
        "llm_retry_base_delay_seconds": 0.0,
    }
    defaults.update(overrides)
    return Settings(**defaults)


def test_gemini_embedding_client_validates_config_and_dimensions() -> None:
    unconfigured = GeminiEmbeddingClient(api_key="", model="gemini-embedding-001", embedding_dim=4)
    with pytest.raises(LLMNonRetryableError) as exc_info:
        unconfigured.embed_texts(["hello"], task_type="RETRIEVAL_QUERY")
    assert exc_info.value.code == "PROVIDER_NOT_CONFIGURED"

    class WrongDimModels:
        def embed_content(self, **_kwargs: Any) -> Any:
            return SimpleNamespace(embeddings=[SimpleNamespace(values=[0.1, 0.2])])

    wrong_dim = GeminiEmbeddingClient(
        api_key="k",
        model="gemini-embedding-001",
        embedding_dim=4,
        sdk_client=SimpleNamespace(models=WrongDimModels()),
    )
    with pytest.raises(LLMNonRetryableError) as dim_exc:
        wrong_dim.embed_texts(["hello"], task_type="RETRIEVAL_QUERY")
    assert dim_exc.value.code == "EMBEDDING_DIMENSION_MISMATCH"


def test_gemini_embedding_client_classifies_errors_and_passes_task_type() -> None:
    captured: list[dict[str, Any]] = []

    class OkModels:
        def embed_content(self, **kwargs: Any) -> Any:
            captured.append(kwargs)
            return SimpleNamespace(
                embeddings=[SimpleNamespace(values=[1.0, 0.0, 0.0, 0.0])]
            )

    client = GeminiEmbeddingClient(
        api_key="k",
        model="gemini-embedding-001",
        embedding_dim=4,
        sdk_client=SimpleNamespace(models=OkModels()),
    )
    vecs = client.embed_texts(["doc chunk"], task_type="RETRIEVAL_DOCUMENT", title="Policy")
    assert vecs == [[1.0, 0.0, 0.0, 0.0]]
    assert captured[0]["config"].task_type == "RETRIEVAL_DOCUMENT"
    assert captured[0]["config"].title == "Policy"
    assert captured[0]["config"].output_dimensionality == 4

    class ErrorModels:
        def embed_content(self, **_kwargs: Any) -> Any:
            raise APIError(code=429, response_json={"error": {"message": "secret"}})

    err_client = GeminiEmbeddingClient(
        api_key="k",
        model="gemini-embedding-001",
        embedding_dim=4,
        sdk_client=SimpleNamespace(models=ErrorModels()),
    )
    with pytest.raises(LLMTransientError) as rate_exc:
        err_client.embed_texts(["q"], task_type="RETRIEVAL_QUERY")
    assert rate_exc.value.code == "PROVIDER_RATE_LIMITED"

    class TimeoutModels:
        def embed_content(self, **_kwargs: Any) -> Any:
            raise httpx.ReadTimeout("timeout")

    to_client = GeminiEmbeddingClient(
        api_key="k",
        model="gemini-embedding-001",
        embedding_dim=4,
        sdk_client=SimpleNamespace(models=TimeoutModels()),
    )
    with pytest.raises(LLMTransientError) as to_exc:
        to_client.embed_texts(["q"], task_type="RETRIEVAL_QUERY")
    assert to_exc.value.code == "PROVIDER_TIMEOUT"


def test_embedding_service_batches_retries_and_hides_secrets(
    caplog: pytest.LogCaptureFixture,
) -> None:
    sleeps: list[float] = []
    stub = StubEmbeddingClient(
        [
            LLMTransientError("PROVIDER_TIMEOUT", "timeout"),
            [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]],
            [[0.0, 0.0, 1.0, 0.0]],
        ]
    )
    service = EmbeddingService(
        client=stub,
        settings=_settings(embedding_batch_size=2),
        sleep_fn=sleeps.append,
        random_fn=lambda: 0.0,
    )

    secret_chunk = "CONFIDENTIAL_DOC_SECRET_XYZ"
    with caplog.at_level(logging.INFO, logger="leadops.ai"):
        vectors = service.embed_documents([secret_chunk, "second", "third"], title="Doc")

    assert len(vectors) == 3
    assert len(stub.calls) == 3  # 1 failed + 1 retry for batch 1 + 1 for batch 2
    assert len(sleeps) == 1
    combined_logs = "\n".join(rec.getMessage() for rec in caplog.records)
    assert secret_chunk not in combined_logs
    assert "secret-embed-key-never-logged" not in combined_logs


def test_assemble_context_caps_budget_and_preserves_metadata() -> None:
    c1 = RetrievedChunk(
        chunk_id=uuid4(),
        document_id=uuid4(),
        title='CRM "Guide"',
        source="synthetic://KB01",
        version=1,
        page_number=2,
        text="CRM discovery covers lead intake.",
        similarity=0.92,
    )
    c2 = RetrievedChunk(
        chunk_id=uuid4(),
        document_id=uuid4(),
        title="Extra",
        source="synthetic://KB02",
        version=1,
        page_number=None,
        text="X" * 500,
        similarity=0.80,
    )
    xml, included = assemble_context([c1, c2], max_chars=240)
    assert len(included) == 1
    assert f'id="{c1.chunk_id}"' in xml
    assert 'page="2"' in xml
    assert "CRM discovery covers lead intake." in xml


def test_rag_llm_validates_citations_and_abstention() -> None:
    c1_id = str(uuid4())
    unknown_id = str(uuid4())

    # Valid cited answer
    ok_stub = StubLLMClient(
        [
            LLMCallResult(
                raw_text=json.dumps(
                    {
                        "answer": "CRM discovery covers lead intake and handoff.",
                        "citation_chunk_ids": [c1_id, c1_id],
                        "abstained": False,
                    }
                )
            )
        ]
    )
    service = LLMService(client=ok_stub, settings=_settings())
    res = service.generate_grounded_answer(
        question="What does CRM discovery cover?",
        context_xml=f'<source_chunks><source_chunk id="{c1_id}">CRM discovery</source_chunk></source_chunks>',
        allowed_chunk_ids={c1_id},
    )
    assert res.abstained is False
    assert res.citation_chunk_ids == [c1_id]

    # Hallucinated chunk ID rejected (F05)
    bad_cit_stub = StubLLMClient(
        [
            LLMCallResult(
                raw_text=json.dumps(
                    {
                        "answer": "Fake claim.",
                        "citation_chunk_ids": [unknown_id],
                        "abstained": False,
                    }
                )
            )
        ]
    )
    bad_cit_service = LLMService(client=bad_cit_stub, settings=_settings())
    with pytest.raises(LLMNonRetryableError) as cit_exc:
        bad_cit_service.generate_grounded_answer(
            question="Price?",
            context_xml="<source_chunks></source_chunks>",
            allowed_chunk_ids={c1_id},
        )
    assert cit_exc.value.code == "INVALID_CITATION_ID"

    # Non-abstained without citations rejected
    ungrounded_stub = StubLLMClient(
        [
            LLMCallResult(
                raw_text=json.dumps(
                    {
                        "answer": "Ungrounded claim.",
                        "citation_chunk_ids": [],
                        "abstained": False,
                    }
                )
            )
        ]
    )
    ungrounded_service = LLMService(client=ungrounded_stub, settings=_settings())
    with pytest.raises(LLMNonRetryableError) as ug_exc:
        ungrounded_service.generate_grounded_answer(
            question="Price?",
            context_xml="<source_chunks></source_chunks>",
            allowed_chunk_ids={c1_id},
        )
    assert ug_exc.value.code == "INVALID_GROUNDING"

    # Abstained empty answer normalizes to standard abstention text
    abstain_stub = StubLLMClient(
        [
            LLMCallResult(
                raw_text=json.dumps(
                    {
                        "answer": "   ",
                        "citation_chunk_ids": [],
                        "abstained": True,
                    }
                )
            )
        ]
    )
    abstain_service = LLMService(client=abstain_stub, settings=_settings())
    abstain_res = abstain_service.generate_grounded_answer(
        question="What is the exact price?",
        context_xml="<source_chunks></source_chunks>",
        allowed_chunk_ids={c1_id},
    )
    assert abstain_res.abstained is True
    assert abstain_res.answer == ABSTENTION_ANSWER
