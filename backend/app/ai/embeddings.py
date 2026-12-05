from collections.abc import Callable
import logging
import random
import time

from app.ai.client import EmbeddingClient, GeminiEmbeddingClient, LLMTransientError
from app.config import Settings, get_settings

logger = logging.getLogger("leadops.ai")


class EmbeddingService:
    """Batches text embeddings with bounded exponential backoff retries."""

    def __init__(
        self,
        *,
        client: EmbeddingClient | None = None,
        settings: Settings | None = None,
        sleep_fn: Callable[[float], None] = time.sleep,
        random_fn: Callable[[], float] = random.random,
    ) -> None:
        self.settings = settings or get_settings()
        self.client: EmbeddingClient = client or GeminiEmbeddingClient(
            api_key=self.settings.gemini_api_key,
            model=self.settings.embedding_model,
            embedding_dim=self.settings.embedding_dim,
            timeout_seconds=self.settings.api_timeout_seconds,
        )
        self.batch_size = max(1, self.settings.embedding_batch_size)
        self.max_retries = max(0, self.settings.llm_max_retries)
        self.base_delay_seconds = max(0.0, self.settings.llm_retry_base_delay_seconds)
        self._sleep = sleep_fn
        self._random = random_fn

    def _embed_batch_with_retries(
        self,
        batch: list[str],
        *,
        task_type: str,
        title: str | None = None,
    ) -> list[list[float]]:
        attempts = 0
        while True:
            attempts += 1
            try:
                return self.client.embed_texts(batch, task_type=task_type, title=title)
            except LLMTransientError as exc:
                if attempts > self.max_retries:
                    raise
                delay = self.base_delay_seconds * (2 ** (attempts - 1))
                jitter = self._random() * min(0.25, self.base_delay_seconds or 0.25)
                logger.warning(
                    "Transient embedding error; retrying attempt=%s code=%s",
                    attempts,
                    exc.code,
                )
                self._sleep(delay + jitter)

    def embed_documents(
        self, texts: list[str], *, title: str | None = None
    ) -> list[list[float]]:
        """Embed document chunks in batches using RETRIEVAL_DOCUMENT task type."""
        return self._embed_all(texts, task_type="RETRIEVAL_DOCUMENT", title=title)

    def embed_query(self, query: str) -> list[float]:
        """Embed a single retrieval query using RETRIEVAL_QUERY task type."""
        vectors = self._embed_all([query], task_type="RETRIEVAL_QUERY", title=None)
        return vectors[0]

    def _embed_all(
        self,
        texts: list[str],
        *,
        task_type: str,
        title: str | None,
    ) -> list[list[float]]:
        if not texts:
            return []

        start = time.monotonic()
        vectors: list[list[float]] = []
        try:
            for idx in range(0, len(texts), self.batch_size):
                batch = texts[idx : idx + self.batch_size]
                vectors.extend(
                    self._embed_batch_with_retries(batch, task_type=task_type, title=title)
                )
        except Exception as exc:
            latency_ms = max(0, int((time.monotonic() - start) * 1000))
            error_code = getattr(exc, "code", type(exc).__name__)
            logger.warning(
                "Embedding failed model=%s task_type=%s count=%s latency_ms=%s error_code=%s",
                self.client.model,
                task_type,
                len(texts),
                latency_ms,
                error_code,
            )
            raise

        latency_ms = max(0, int((time.monotonic() - start) * 1000))
        logger.info(
            "Embedding succeeded model=%s task_type=%s count=%s latency_ms=%s",
            self.client.model,
            task_type,
            len(texts),
            latency_ms,
        )
        return vectors
