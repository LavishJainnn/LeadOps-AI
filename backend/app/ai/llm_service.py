from collections.abc import Callable
from dataclasses import dataclass
import json
import logging
import random
import time

from pydantic import BaseModel, ValidationError

from app.ai.client import (
    GeminiClient,
    LLMCallResult,
    LLMNonRetryableError,
    LLMTransientError,
    StructuredLLMClient,
)
from app.ai.prompts import (
    DRAFT_PROMPT_VERSION,
    DRAFT_SYSTEM_INSTRUCTION,
    EXTRACTION_PROMPT_VERSION,
    EXTRACTION_SYSTEM_INSTRUCTION,
    RAG_PROMPT_VERSION,
    RAG_SYSTEM_INSTRUCTION,
    build_draft_user_prompt,
    build_extraction_user_prompt,
    build_rag_user_prompt,
)
from app.config import Settings, get_settings
from app.rag.context import ABSTENTION_ANSWER
from app.schemas.draft import DraftGenerationPayload, DraftGenerationSchema
from app.schemas.extraction import (
    LeadExtractionPayload,
    LeadExtractionSchema,
    StoredLeadExtraction,
)
from app.schemas.rag import KnowledgeAnswerSchema

logger = logging.getLogger("leadops.ai")


@dataclass(frozen=True)
class ExtractionExecutionResult:
    """Validated structured extraction along with safe execution telemetry."""

    extraction: LeadExtractionPayload
    latency_ms: int
    attempts: int
    model: str
    prompt_version: str
    input_tokens: int | None = None
    output_tokens: int | None = None


@dataclass(frozen=True)
class GroundedAnswerExecutionResult:
    """Validated grounded RAG answer along with verified citations and telemetry."""

    answer: str
    citation_chunk_ids: list[str]
    abstained: bool
    latency_ms: int
    attempts: int
    model: str
    prompt_version: str
    input_tokens: int | None = None
    output_tokens: int | None = None


@dataclass(frozen=True)
class DraftGenerationExecutionResult:
    """Validated grounded draft reply along with verified citations and telemetry."""

    body: str
    citation_chunk_ids: list[str]
    abstained: bool
    clarification_needed: bool
    latency_ms: int
    attempts: int
    model: str
    prompt_version: str
    input_tokens: int | None = None
    output_tokens: int | None = None


class LLMService:
    """Orchestrates bounded retries, structured JSON parsing, and Pydantic validation."""

    def __init__(
        self,
        *,
        client: StructuredLLMClient | None = None,
        settings: Settings | None = None,
        sleep_fn: Callable[[float], None] = time.sleep,
        random_fn: Callable[[], float] = random.random,
    ) -> None:
        self.settings = settings or get_settings()
        self.client: StructuredLLMClient = client or GeminiClient(
            api_key=self.settings.gemini_api_key,
            model=self.settings.llm_model,
            timeout_seconds=self.settings.api_timeout_seconds,
            max_output_tokens=self.settings.llm_max_output_tokens,
        )
        self.max_retries = max(0, self.settings.llm_max_retries)
        self.base_delay_seconds = max(0.0, self.settings.llm_retry_base_delay_seconds)
        self.prompt_version = self.settings.extraction_prompt_version or EXTRACTION_PROMPT_VERSION
        self.rag_prompt_version = self.settings.rag_prompt_version or RAG_PROMPT_VERSION
        self.draft_prompt_version = self.settings.draft_prompt_version or DRAFT_PROMPT_VERSION
        self._sleep = sleep_fn
        self._random = random_fn

    def _call_with_retries(
        self,
        *,
        system_instruction: str,
        user_prompt: str,
        response_schema: type[BaseModel],
    ) -> tuple[LLMCallResult, int]:
        attempts = 0
        while True:
            attempts += 1
            try:
                result = self.client.generate_structured_json(
                    system_instruction=system_instruction,
                    user_prompt=user_prompt,
                    response_schema=response_schema,
                )
                return result, attempts
            except LLMTransientError as exc:
                if attempts > self.max_retries:
                    raise
                delay = self.base_delay_seconds * (2 ** (attempts - 1))
                jitter = self._random() * min(0.25, self.base_delay_seconds or 0.25)
                logger.warning(
                    "Transient AI error; retrying attempt=%s code=%s",
                    attempts,
                    exc.code,
                )
                self._sleep(delay + jitter)

    @staticmethod
    def _decode_json_object(raw_text: str, *, error_code: str, refusal_msg: str) -> dict:
        try:
            parsed = json.loads(raw_text)
        except json.JSONDecodeError as exc:
            raise LLMNonRetryableError(
                error_code,
                "Model returned malformed JSON.",
            ) from exc

        if not isinstance(parsed, dict):
            raise LLMNonRetryableError(
                error_code,
                "Model output must be a JSON object.",
            )

        if isinstance(parsed.get("refusal"), str) and parsed["refusal"].strip():
            raise LLMNonRetryableError("MODEL_REFUSAL", refusal_msg)

        return parsed

    def extract_lead_requirements(self, message: str) -> ExtractionExecutionResult:
        """Extract and validate structured lead requirements from a normalized enquiry message."""
        start = time.monotonic()
        user_prompt = build_extraction_user_prompt(
            message, max_chars=self.settings.llm_max_input_chars
        )

        attempts = 0
        try:
            call_result, attempts = self._call_with_retries(
                system_instruction=EXTRACTION_SYSTEM_INSTRUCTION,
                user_prompt=user_prompt,
                response_schema=LeadExtractionSchema,
            )
            extraction = self._parse_and_validate_extraction(
                call_result.raw_text, source_message=message
            )
        except Exception as exc:
            latency_ms = max(0, int((time.monotonic() - start) * 1000))
            error_code = getattr(exc, "code", type(exc).__name__)
            logger.warning(
                "Lead extraction failed model=%s prompt_version=%s latency_ms=%s attempts=%s error_code=%s",
                self.client.model,
                self.prompt_version,
                latency_ms,
                attempts,
                error_code,
            )
            raise

        latency_ms = max(0, int((time.monotonic() - start) * 1000))
        logger.info(
            "Lead extraction succeeded model=%s prompt_version=%s latency_ms=%s attempts=%s input_tokens=%s output_tokens=%s",
            self.client.model,
            self.prompt_version,
            latency_ms,
            attempts,
            call_result.input_tokens,
            call_result.output_tokens,
        )
        return ExtractionExecutionResult(
            extraction=extraction,
            latency_ms=latency_ms,
            attempts=attempts,
            model=self.client.model,
            prompt_version=self.prompt_version,
            input_tokens=call_result.input_tokens,
            output_tokens=call_result.output_tokens,
        )

    def generate_grounded_answer(
        self,
        *,
        question: str,
        context_xml: str,
        allowed_chunk_ids: set[str],
    ) -> GroundedAnswerExecutionResult:
        """Generate a grounded RAG answer and strictly validate cited chunk IDs."""
        start = time.monotonic()
        user_prompt = build_rag_user_prompt(question, context_xml)

        attempts = 0
        try:
            call_result, attempts = self._call_with_retries(
                system_instruction=RAG_SYSTEM_INSTRUCTION,
                user_prompt=user_prompt,
                response_schema=KnowledgeAnswerSchema,
            )
            validated = self._parse_and_validate_rag_answer(
                call_result.raw_text, allowed_chunk_ids=allowed_chunk_ids
            )
        except Exception as exc:
            latency_ms = max(0, int((time.monotonic() - start) * 1000))
            error_code = getattr(exc, "code", type(exc).__name__)
            logger.warning(
                "RAG generation failed model=%s prompt_version=%s latency_ms=%s attempts=%s error_code=%s",
                self.client.model,
                self.rag_prompt_version,
                latency_ms,
                attempts,
                error_code,
            )
            raise

        latency_ms = max(0, int((time.monotonic() - start) * 1000))
        logger.info(
            "RAG generation succeeded model=%s prompt_version=%s abstained=%s citations=%s latency_ms=%s attempts=%s input_tokens=%s output_tokens=%s",
            self.client.model,
            self.rag_prompt_version,
            validated.abstained,
            len(validated.citation_chunk_ids),
            latency_ms,
            attempts,
            call_result.input_tokens,
            call_result.output_tokens,
        )
        return GroundedAnswerExecutionResult(
            answer=validated.answer,
            citation_chunk_ids=validated.citation_chunk_ids,
            abstained=validated.abstained,
            latency_ms=latency_ms,
            attempts=attempts,
            model=self.client.model,
            prompt_version=self.rag_prompt_version,
            input_tokens=call_result.input_tokens,
            output_tokens=call_result.output_tokens,
        )

    def generate_lead_draft(
        self,
        *,
        message: str,
        extraction: StoredLeadExtraction,
        context_xml: str,
        allowed_chunk_ids: set[str],
    ) -> DraftGenerationExecutionResult:
        """Generate a grounded sales reply draft and strictly validate cited chunk IDs."""
        start = time.monotonic()
        user_prompt = build_draft_user_prompt(
            message=message,
            category=extraction.category,
            requirements=extraction.requirements,
            budget_inr=extraction.budget_inr,
            urgency=extraction.urgency,
            qualification=extraction.qualification,
            context_xml=context_xml,
            max_chars=self.settings.llm_max_input_chars,
        )

        attempts = 0
        try:
            call_result, attempts = self._call_with_retries(
                system_instruction=DRAFT_SYSTEM_INSTRUCTION,
                user_prompt=user_prompt,
                response_schema=DraftGenerationSchema,
            )
            validated = self._parse_and_validate_draft(
                call_result.raw_text, allowed_chunk_ids=allowed_chunk_ids
            )
        except Exception as exc:
            latency_ms = max(0, int((time.monotonic() - start) * 1000))
            error_code = getattr(exc, "code", type(exc).__name__)
            logger.warning(
                "Draft generation failed model=%s prompt_version=%s latency_ms=%s attempts=%s error_code=%s",
                self.client.model,
                self.draft_prompt_version,
                latency_ms,
                attempts,
                error_code,
            )
            raise

        latency_ms = max(0, int((time.monotonic() - start) * 1000))
        logger.info(
            "Draft generation succeeded model=%s prompt_version=%s abstained=%s clarification_needed=%s citations=%s latency_ms=%s attempts=%s input_tokens=%s output_tokens=%s",
            self.client.model,
            self.draft_prompt_version,
            validated.abstained,
            validated.clarification_needed,
            len(validated.citation_chunk_ids),
            latency_ms,
            attempts,
            call_result.input_tokens,
            call_result.output_tokens,
        )
        return DraftGenerationExecutionResult(
            body=validated.body,
            citation_chunk_ids=validated.citation_chunk_ids,
            abstained=validated.abstained,
            clarification_needed=validated.clarification_needed,
            latency_ms=latency_ms,
            attempts=attempts,
            model=self.client.model,
            prompt_version=self.draft_prompt_version,
            input_tokens=call_result.input_tokens,
            output_tokens=call_result.output_tokens,
        )

    @classmethod
    def _parse_and_validate_extraction(
        cls, raw_text: str, *, source_message: str
    ) -> LeadExtractionPayload:
        parsed = cls._decode_json_object(
            raw_text,
            error_code="INVALID_EXTRACTION_SCHEMA",
            refusal_msg="Model refused to extract lead requirements.",
        )
        try:
            return LeadExtractionPayload.model_validate(
                parsed,
                context={"source_message": source_message},
            )
        except ValidationError as exc:
            raise LLMNonRetryableError(
                "INVALID_EXTRACTION_SCHEMA",
                "Model extraction output failed schema validation.",
            ) from exc

    @staticmethod
    def _validate_citation_ids(
        raw_ids: list[str], *, allowed_chunk_ids: set[str]
    ) -> list[str]:
        deduped_ids: list[str] = []
        seen: set[str] = set()
        for raw_id in raw_ids:
            cid = raw_id.strip()
            if cid not in allowed_chunk_ids:
                raise LLMNonRetryableError(
                    "INVALID_CITATION_ID",
                    "Model cited an unknown or inactive source chunk.",
                )
            if cid not in seen:
                seen.add(cid)
                deduped_ids.append(cid)
        return deduped_ids

    @classmethod
    def _parse_and_validate_rag_answer(
        cls, raw_text: str, *, allowed_chunk_ids: set[str]
    ) -> KnowledgeAnswerSchema:
        parsed = cls._decode_json_object(
            raw_text,
            error_code="INVALID_RAG_SCHEMA",
            refusal_msg="Model refused to answer knowledge query.",
        )
        try:
            schema_out = KnowledgeAnswerSchema.model_validate(parsed)
        except ValidationError as exc:
            raise LLMNonRetryableError(
                "INVALID_RAG_SCHEMA",
                "Model RAG output failed schema validation.",
            ) from exc

        deduped_ids = cls._validate_citation_ids(
            schema_out.citation_chunk_ids, allowed_chunk_ids=allowed_chunk_ids
        )

        answer = schema_out.answer.strip()
        if schema_out.abstained:
            if not answer:
                answer = ABSTENTION_ANSWER
        else:
            if not answer:
                raise LLMNonRetryableError(
                    "INVALID_RAG_SCHEMA",
                    "Model returned an empty grounded answer.",
                )
            if not deduped_ids:
                raise LLMNonRetryableError(
                    "INVALID_GROUNDING",
                    "Grounded answer must cite at least one approved source chunk.",
                )

        return KnowledgeAnswerSchema(
            answer=answer,
            citation_chunk_ids=deduped_ids,
            abstained=schema_out.abstained,
        )

    @classmethod
    def _parse_and_validate_draft(
        cls, raw_text: str, *, allowed_chunk_ids: set[str]
    ) -> DraftGenerationPayload:
        parsed = cls._decode_json_object(
            raw_text,
            error_code="INVALID_DRAFT_SCHEMA",
            refusal_msg="Model refused to generate draft reply.",
        )
        try:
            draft_out = DraftGenerationPayload.model_validate(parsed)
        except ValidationError as exc:
            raise LLMNonRetryableError(
                "INVALID_DRAFT_SCHEMA",
                "Model draft output failed schema validation.",
            ) from exc

        deduped_ids = cls._validate_citation_ids(
            draft_out.citation_chunk_ids, allowed_chunk_ids=allowed_chunk_ids
        )
        if not draft_out.abstained and not deduped_ids:
            raise LLMNonRetryableError(
                "INVALID_GROUNDING",
                "Non-abstaining draft must cite at least one approved source chunk.",
            )

        return DraftGenerationPayload(
            body=draft_out.body,
            citation_chunk_ids=deduped_ids,
            abstained=draft_out.abstained,
            clarification_needed=draft_out.clarification_needed,
        )
