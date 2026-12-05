from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Protocol, TypeVar

from google import genai
from google.genai import types
from google.genai.errors import APIError
import httpx
from pydantic import BaseModel

_T = TypeVar("_T")

_REFUSAL_FINISH_REASONS = {
    "SAFETY",
    "RECITATION",
    "PROHIBITED_CONTENT",
    "BLOCKLIST",
    "SPII",
    "IMAGE_SAFETY",
    "MALFORMED_FUNCTION_CALL",
}


class LLMProviderError(Exception):
    """Base error for classified AI provider and model output failures."""

    def __init__(self, code: str, message: str, *, retryable: bool) -> None:
        self.code = code
        self.message = message
        self.retryable = retryable
        super().__init__(message)


class LLMTransientError(LLMProviderError):
    """Retryable transient error (timeout, 429 rate limit, 5xx, network failure)."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(code, message, retryable=True)


class LLMNonRetryableError(LLMProviderError):
    """Non-retryable error (auth failure, refusal, schema violation, bad request)."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(code, message, retryable=False)


@dataclass(frozen=True)
class LLMCallResult:
    """Normalized provider response payload and safe token/finish metadata."""

    raw_text: str
    input_tokens: int | None = None
    output_tokens: int | None = None
    finish_reason: str | None = None


class StructuredLLMClient(Protocol):
    """Protocol implemented by GeminiClient and test doubles."""

    model: str

    def generate_structured_json(
        self,
        *,
        system_instruction: str,
        user_prompt: str,
        response_schema: type[BaseModel],
    ) -> LLMCallResult:
        """Execute a structured JSON generation call and return normalized output."""
        ...


class EmbeddingClient(Protocol):
    """Protocol implemented by GeminiEmbeddingClient and test doubles."""

    model: str
    embedding_dim: int

    def embed_texts(
        self,
        texts: list[str],
        *,
        task_type: str,
        title: str | None = None,
    ) -> list[list[float]]:
        """Generate embedding vectors for a batch of input strings."""
        ...


def _normalize_enum_name(value: Any) -> str | None:
    if value is None:
        return None
    name = getattr(value, "name", None)
    if isinstance(name, str):
        return name.upper()
    return str(value).split(".")[-1].upper()


class _BaseGeminiClient:
    """Shared google-genai SDK initialization, timeout, and error classification."""

    def __init__(
        self,
        *,
        api_key: str,
        model: str,
        timeout_seconds: int = 20,
        sdk_client: Any | None = None,
    ) -> None:
        self.api_key = api_key.strip()
        self.model = model
        self.timeout_seconds = timeout_seconds
        self._sdk_client = sdk_client

    def _get_sdk_client(self) -> Any:
        if self._sdk_client is not None:
            return self._sdk_client
        if not self.api_key:
            raise LLMNonRetryableError(
                "PROVIDER_NOT_CONFIGURED",
                "Gemini API key is not configured.",
            )
        timeout_ms = max(1000, int(self.timeout_seconds * 1000))
        self._sdk_client = genai.Client(
            api_key=self.api_key,
            http_options=types.HttpOptions(timeout=timeout_ms),
        )
        return self._sdk_client

    @staticmethod
    def _classify_api_error(exc: APIError) -> LLMProviderError:
        status_code = getattr(exc, "code", None)
        if status_code in (401, 403):
            return LLMNonRetryableError(
                "PROVIDER_AUTH_ERROR",
                "AI provider authentication failed.",
            )
        if status_code == 429:
            return LLMTransientError(
                "PROVIDER_RATE_LIMITED",
                "AI provider rate limit exceeded.",
            )
        if status_code in (408, 504):
            return LLMTransientError(
                "PROVIDER_TIMEOUT",
                "AI provider request timed out.",
            )
        if isinstance(status_code, int) and status_code >= 500:
            return LLMTransientError(
                "PROVIDER_UNAVAILABLE",
                "AI provider service is temporarily unavailable.",
            )
        return LLMNonRetryableError(
            "PROVIDER_BAD_REQUEST",
            "AI provider rejected the request.",
        )

    def _call_sdk(self, fn: Callable[[Any], _T]) -> _T:
        client = self._get_sdk_client()
        try:
            return fn(client)
        except APIError as exc:
            raise self._classify_api_error(exc) from exc
        except (TimeoutError, httpx.TimeoutException) as exc:
            raise LLMTransientError(
                "PROVIDER_TIMEOUT",
                "AI provider request timed out.",
            ) from exc
        except (httpx.TransportError, ConnectionError, OSError) as exc:
            raise LLMTransientError(
                "PROVIDER_UNAVAILABLE",
                "AI provider connection failed.",
            ) from exc


class GeminiClient(_BaseGeminiClient):
    """Wrapper around the official google-genai SDK for structured JSON generation."""

    def __init__(
        self,
        *,
        api_key: str,
        model: str,
        timeout_seconds: int = 20,
        max_output_tokens: int = 1024,
        sdk_client: Any | None = None,
    ) -> None:
        super().__init__(
            api_key=api_key,
            model=model,
            timeout_seconds=timeout_seconds,
            sdk_client=sdk_client,
        )
        self.max_output_tokens = max_output_tokens

    def generate_structured_json(
        self,
        *,
        system_instruction: str,
        user_prompt: str,
        response_schema: type[BaseModel],
    ) -> LLMCallResult:
        """Invoke Gemini generate_content with structured output schema and safe error mapping."""
        config = types.GenerateContentConfig(
            system_instruction=system_instruction,
            temperature=0.0,
            max_output_tokens=self.max_output_tokens,
            response_mime_type="application/json",
            response_schema=response_schema,
        )
        response = self._call_sdk(
            lambda client: client.models.generate_content(
                model=self.model,
                contents=user_prompt,
                config=config,
            )
        )

        prompt_feedback = getattr(response, "prompt_feedback", None)
        block_reason = _normalize_enum_name(getattr(prompt_feedback, "block_reason", None))
        if block_reason and block_reason != "BLOCK_REASON_UNSPECIFIED":
            raise LLMNonRetryableError(
                "MODEL_REFUSAL",
                "AI model refused to process the request.",
            )

        candidates = getattr(response, "candidates", None) or []
        finish_reason: str | None = None
        if candidates:
            finish_reason = _normalize_enum_name(getattr(candidates[0], "finish_reason", None))
            if finish_reason in _REFUSAL_FINISH_REASONS:
                raise LLMNonRetryableError(
                    "MODEL_REFUSAL",
                    "AI model refused to generate a response.",
                )

        raw_text = getattr(response, "text", None)
        if not isinstance(raw_text, str) or not raw_text.strip():
            raise LLMNonRetryableError(
                "MODEL_REFUSAL",
                "AI model returned an empty response.",
            )

        usage = getattr(response, "usage_metadata", None)
        input_tokens = getattr(usage, "prompt_token_count", None) if usage else None
        output_tokens = getattr(usage, "candidates_token_count", None) if usage else None

        return LLMCallResult(
            raw_text=raw_text.strip(),
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            finish_reason=finish_reason,
        )


class GeminiEmbeddingClient(_BaseGeminiClient):
    """Wrapper around google-genai embed_content with dimension verification."""

    def __init__(
        self,
        *,
        api_key: str,
        model: str,
        embedding_dim: int = 1536,
        timeout_seconds: int = 20,
        sdk_client: Any | None = None,
    ) -> None:
        super().__init__(
            api_key=api_key,
            model=model,
            timeout_seconds=timeout_seconds,
            sdk_client=sdk_client,
        )
        self.embedding_dim = embedding_dim

    def embed_texts(
        self,
        texts: list[str],
        *,
        task_type: str,
        title: str | None = None,
    ) -> list[list[float]]:
        """Embed a batch of strings and verify returned embedding dimensions."""
        if not texts:
            return []

        config_kwargs: dict[str, Any] = {
            "output_dimensionality": self.embedding_dim,
            "task_type": task_type,
        }
        if title and task_type == "RETRIEVAL_DOCUMENT":
            config_kwargs["title"] = title
        config = types.EmbedContentConfig(**config_kwargs)

        response = self._call_sdk(
            lambda client: client.models.embed_content(
                model=self.model,
                contents=texts,
                config=config,
            )
        )

        raw_embeddings = getattr(response, "embeddings", None) or []
        if len(raw_embeddings) != len(texts):
            raise LLMNonRetryableError(
                "EMBEDDING_COUNT_MISMATCH",
                "AI provider returned an unexpected number of embeddings.",
            )

        vectors: list[list[float]] = []
        for item in raw_embeddings:
            values = getattr(item, "values", None)
            if not isinstance(values, list) or len(values) != self.embedding_dim:
                raise LLMNonRetryableError(
                    "EMBEDDING_DIMENSION_MISMATCH",
                    "AI provider returned an embedding with unexpected dimensions.",
                )
            vectors.append([float(v) for v in values])

        return vectors
