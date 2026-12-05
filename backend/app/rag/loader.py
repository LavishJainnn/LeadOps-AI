from dataclasses import dataclass
import hashlib
from io import BytesIO
from pathlib import Path
import re

from pypdf import PdfReader
from pypdf.errors import PdfReadError

from app.exceptions import DomainError

ALLOWED_EXTENSIONS = {".txt", ".md", ".markdown", ".pdf"}
TEXT_CONTENT_TYPES = {"text/plain", "text/markdown", "text/x-markdown", "application/octet-stream"}
PDF_CONTENT_TYPES = {"application/pdf", "application/octet-stream"}

_INLINE_SPACE_RE = re.compile(r"[ \t]+")
_MULTI_NEWLINE_RE = re.compile(r"\n{3,}")


@dataclass(frozen=True)
class PageText:
    """Normalized text extracted from a document page (page_number is None for plain text/MD)."""

    page_number: int | None
    text: str


@dataclass(frozen=True)
class LoadedDocument:
    """Validated, normalized document pages with SHA-256 content hash."""

    pages: list[PageText]
    full_text: str
    content_hash: str


def normalize_document_text(text: str) -> str:
    """Normalize line endings and excess whitespace while preserving headings and paragraphs."""
    unified = text.replace("\r\n", "\n").replace("\r", "\n")
    lines = [_INLINE_SPACE_RE.sub(" ", line).strip() for line in unified.split("\n")]
    collapsed = _MULTI_NEWLINE_RE.sub("\n\n", "\n".join(lines))
    return collapsed.strip()


def compute_content_hash(text: str) -> str:
    """Compute deterministic SHA-256 hex digest over normalized document text."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def load_document_bytes(
    *,
    filename: str,
    raw_bytes: bytes,
    content_type: str | None = None,
    max_bytes: int = 5 * 1024 * 1024,
) -> LoadedDocument:
    """Validate and extract normalized text from PDF, plain text, or Markdown uploads."""
    if not filename or not filename.strip():
        raise DomainError(422, "INVALID_FILENAME", "Document filename is required.")

    ext = Path(filename.strip()).suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise DomainError(
            422,
            "UNSUPPORTED_DOCUMENT_TYPE",
            "Only .pdf, .txt, and .md documents are supported.",
        )

    normalized_ct = content_type.split(";")[0].strip().lower() if content_type else None
    if normalized_ct:
        allowed_cts = PDF_CONTENT_TYPES if ext == ".pdf" else TEXT_CONTENT_TYPES
        if normalized_ct not in allowed_cts:
            raise DomainError(
                422,
                "UNSUPPORTED_DOCUMENT_TYPE",
                f"Content-Type '{normalized_ct}' does not match {ext} document.",
            )

    if len(raw_bytes) == 0:
        raise DomainError(422, "EMPTY_DOCUMENT", "Uploaded document must not be empty.")

    if len(raw_bytes) > max_bytes:
        raise DomainError(
            422,
            "DOCUMENT_TOO_LARGE",
            f"Document exceeds maximum allowed size of {max_bytes} bytes.",
        )

    if ext == ".pdf":
        pages = _extract_pdf_pages(raw_bytes)
    else:
        pages = _extract_text_page(raw_bytes)

    full_text = "\n\n".join(page.text for page in pages)
    return LoadedDocument(
        pages=pages,
        full_text=full_text,
        content_hash=compute_content_hash(full_text),
    )


def _extract_text_page(raw_bytes: bytes) -> list[PageText]:
    try:
        decoded = raw_bytes.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise DomainError(
            422,
            "INVALID_TEXT_ENCODING",
            "Text and Markdown documents must be valid UTF-8.",
        ) from exc

    normalized = normalize_document_text(decoded)
    if not normalized:
        raise DomainError(422, "EMPTY_DOCUMENT", "Document contains no extractable text.")
    return [PageText(page_number=None, text=normalized)]


def _extract_pdf_pages(raw_bytes: bytes) -> list[PageText]:
    try:
        reader = PdfReader(BytesIO(raw_bytes))
        pages: list[PageText] = []
        for page_index, page in enumerate(reader.pages, start=1):
            extracted = page.extract_text() or ""
            normalized = normalize_document_text(extracted)
            if normalized:
                pages.append(PageText(page_number=page_index, text=normalized))
    except (PdfReadError, ValueError, TypeError, KeyError, IndexError) as exc:
        raise DomainError(
            422,
            "INVALID_PDF",
            "Uploaded PDF could not be parsed.",
        ) from exc

    if not pages:
        raise DomainError(
            422,
            "EMPTY_OR_IMAGE_ONLY_PDF",
            "PDF contains no extractable text; image-only PDFs are not supported.",
        )
    return pages
