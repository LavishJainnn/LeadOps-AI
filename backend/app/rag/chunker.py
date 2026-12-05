from dataclasses import dataclass
import re

from app.rag.loader import PageText, normalize_document_text

_TOKEN_RE = re.compile(r"\w+|[^\w\s]")
_SEGMENT_RE = re.compile(r"\S+\s*")


@dataclass(frozen=True)
class TextChunk:
    """Chunked document segment with sequential ordinal and page metadata."""

    ordinal: int
    text: str
    page_number: int | None
    token_count: int


def count_tokens(text: str) -> int:
    """Deterministic subword-like token count estimator for chunk sizing."""
    if not text or not text.strip():
        return 0
    return max(1, len(_TOKEN_RE.findall(text)))


def chunk_pages(
    pages: list[PageText],
    *,
    target_tokens: int = 350,
    overlap_tokens: int = 50,
) -> list[TextChunk]:
    """Split normalized pages into overlapping token windows while preserving page metadata."""
    if target_tokens <= 0:
        raise ValueError("target_tokens must be positive")
    if overlap_tokens < 0 or overlap_tokens >= target_tokens:
        raise ValueError("overlap_tokens must satisfy 0 <= overlap_tokens < target_tokens")

    chunks: list[TextChunk] = []
    ordinal = 0

    for page in pages:
        segments = _SEGMENT_RE.findall(page.text)
        if not segments:
            continue

        seg_tokens = [max(1, count_tokens(seg)) for seg in segments]
        start = 0
        n = len(segments)

        while start < n:
            token_sum = 0
            end = start
            while end < n and (end == start or token_sum + seg_tokens[end] <= target_tokens):
                token_sum += seg_tokens[end]
                end += 1

            chunk_text = "".join(segments[start:end]).strip()
            if chunk_text:
                chunks.append(
                    TextChunk(
                        ordinal=ordinal,
                        text=chunk_text,
                        page_number=page.page_number,
                        token_count=count_tokens(chunk_text),
                    )
                )
                ordinal += 1

            if end >= n:
                break

            # Step backward from `end` until we accumulate up to `overlap_tokens`.
            overlap_sum = 0
            next_start = end
            while next_start > start + 1 and overlap_sum + seg_tokens[next_start - 1] <= overlap_tokens:
                next_start -= 1
                overlap_sum += seg_tokens[next_start]

            # Ensure forward progress even if a single segment exceeds target_tokens.
            if next_start <= start:
                next_start = end
            start = next_start

    return chunks


def chunk_fixture_text(content: str) -> list[TextChunk]:
    """Create a single normalized chunk for short synthetic fixture documents."""
    normalized = normalize_document_text(content)
    if not normalized:
        return []
    return [
        TextChunk(
            ordinal=0,
            text=normalized,
            page_number=None,
            token_count=count_tokens(normalized),
        )
    ]
