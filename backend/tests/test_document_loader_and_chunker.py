import pytest

from app.exceptions import DomainError
from app.rag.chunker import chunk_fixture_text, chunk_pages, count_tokens
from app.rag.loader import PageText, load_document_bytes, normalize_document_text


def _build_minimal_pdf(page_texts: list[str]) -> bytes:
    """Build a minimal valid multi-page PDF with Helvetica text streams (or blank pages)."""
    objects: list[bytes] = []

    # 1: Catalog, 2: Pages, 3: Font
    page_obj_nums: list[int] = []
    next_num = 4
    page_entries: list[tuple[int, int, str]] = []
    for text in page_texts:
        p_num = next_num
        c_num = next_num + 1
        next_num += 2
        page_obj_nums.append(p_num)
        page_entries.append((p_num, c_num, text))

    kids_str = " ".join(f"{n} 0 R" for n in page_obj_nums)
    objects.append(b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n")
    objects.append(
        f"2 0 obj\n<< /Type /Pages /Kids [{kids_str}] /Count {len(page_obj_nums)} >>\nendobj\n".encode(
            "ascii"
        )
    )
    objects.append(
        b"3 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>\nendobj\n"
    )

    for p_num, c_num, text in page_entries:
        objects.append(
            (
                f"{p_num} 0 obj\n"
                f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
                f"/Resources << /Font << /F1 3 0 R >> >> /Contents {c_num} 0 R >>\n"
                f"endobj\n"
            ).encode("ascii")
        )
        if text:
            escaped = text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
            stream = f"BT /F1 12 Tf 72 720 Td ({escaped}) Tj ET".encode("latin-1")
        else:
            stream = b""
        objects.append(
            f"{c_num} 0 obj\n<< /Length {len(stream)} >>\nstream\n".encode("ascii")
            + stream
            + b"\nendstream\nendobj\n"
        )

    header = b"%PDF-1.4\n"
    offsets: list[int] = []
    body = bytearray(header)
    for obj in objects:
        offsets.append(len(body))
        body.extend(obj)

    xref_pos = len(body)
    body.extend(f"xref\n0 {len(objects) + 1}\n".encode("ascii"))
    body.extend(b"0000000000 65535 f \n")
    for off in offsets:
        body.extend(f"{off:010d} 00000 n \n".encode("ascii"))
    body.extend(
        f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref_pos}\n%%EOF\n".encode(
            "ascii"
        )
    )
    return bytes(body)


def test_load_txt_and_md_normalizes_whitespace_preserving_headings() -> None:
    raw_md = b"# Heading One\r\n\r\n\r\nLine   with   spaces.\n\n\n## Subheading\nMore text.  "
    loaded = load_document_bytes(
        filename="policy.md",
        raw_bytes=raw_md,
        content_type="text/markdown",
    )
    assert len(loaded.pages) == 1
    assert loaded.pages[0].page_number is None
    assert loaded.full_text == "# Heading One\n\nLine with spaces.\n\n## Subheading\nMore text."
    assert len(loaded.content_hash) == 64

    loaded_txt = load_document_bytes(
        filename="notes.txt",
        raw_bytes=b"Simple plain text policy.",
        content_type="text/plain; charset=utf-8",
    )
    assert loaded_txt.pages[0].page_number is None
    assert loaded_txt.full_text == "Simple plain text policy."


def test_load_multipage_pdf_preserves_page_numbers() -> None:
    pdf_bytes = _build_minimal_pdf(
        [
            "Page one CRM discovery policy.",
            "",  # blank page skipped
            "Page three pricing approval rule.",
        ]
    )
    loaded = load_document_bytes(
        filename="handbook.pdf",
        raw_bytes=pdf_bytes,
        content_type="application/pdf",
    )
    assert len(loaded.pages) == 2
    assert loaded.pages[0].page_number == 1
    assert "Page one CRM discovery policy." in loaded.pages[0].text
    assert loaded.pages[1].page_number == 3
    assert "Page three pricing approval rule." in loaded.pages[1].text


@pytest.mark.parametrize(
    ("filename", "raw_bytes", "content_type", "expected_code"),
    [
        ("", b"hello", "text/plain", "INVALID_FILENAME"),
        ("malware.exe", b"MZ", "application/octet-stream", "UNSUPPORTED_DOCUMENT_TYPE"),
        ("notes.txt", b"hello", "image/png", "UNSUPPORTED_DOCUMENT_TYPE"),
        ("empty.txt", b"", "text/plain", "EMPTY_DOCUMENT"),
        ("blank.md", b"   \n\n  ", "text/markdown", "EMPTY_DOCUMENT"),
        ("bad.txt", b"\xff\xfe\xfd", "text/plain", "INVALID_TEXT_ENCODING"),
        ("corrupt.pdf", b"not-a-pdf", "application/pdf", "INVALID_PDF"),
    ],
)
def test_load_document_rejects_invalid_inputs(
    filename: str,
    raw_bytes: bytes,
    content_type: str | None,
    expected_code: str,
) -> None:
    with pytest.raises(DomainError) as exc_info:
        load_document_bytes(
            filename=filename,
            raw_bytes=raw_bytes,
            content_type=content_type,
        )
    assert exc_info.value.status_code == 422
    assert exc_info.value.code == expected_code


def test_load_rejects_oversized_and_image_only_pdf() -> None:
    with pytest.raises(DomainError) as size_exc:
        load_document_bytes(
            filename="big.txt",
            raw_bytes=b"a" * 101,
            content_type="text/plain",
            max_bytes=100,
        )
    assert size_exc.value.status_code == 422
    assert size_exc.value.code == "DOCUMENT_TOO_LARGE"

    blank_pdf = _build_minimal_pdf(["", ""])
    with pytest.raises(DomainError) as pdf_exc:
        load_document_bytes(
            filename="scanned.pdf",
            raw_bytes=blank_pdf,
            content_type="application/pdf",
        )
    assert pdf_exc.value.status_code == 422
    assert pdf_exc.value.code == "EMPTY_OR_IMAGE_ONLY_PDF"


def test_chunk_pages_respects_token_size_overlap_and_page_metadata() -> None:
    page1_words = [f"alpha{i}" for i in range(420)]
    page2_words = [f"beta{i}" for i in range(80)]
    pages = [
        PageText(page_number=1, text=" ".join(page1_words)),
        PageText(page_number=2, text=" ".join(page2_words)),
    ]

    chunks = chunk_pages(pages, target_tokens=350, overlap_tokens=50)
    assert len(chunks) == 3
    assert [c.ordinal for c in chunks] == [0, 1, 2]
    assert chunks[0].page_number == 1
    assert chunks[1].page_number == 1
    assert chunks[2].page_number == 2
    assert chunks[0].token_count == 350
    assert chunks[2].token_count == 80

    # Verify 50-token overlap between chunk 0 tail and chunk 1 head
    c0_tokens = chunks[0].text.split()
    c1_tokens = chunks[1].text.split()
    assert c0_tokens[-50:] == c1_tokens[:50]


def test_chunk_fixture_text_produces_single_chunk() -> None:
    chunks = chunk_fixture_text("Demo policy:   CRM discovery   covers intake.  ")
    assert len(chunks) == 1
    assert chunks[0].ordinal == 0
    assert chunks[0].page_number is None
    assert chunks[0].token_count == count_tokens(chunks[0].text)
    assert normalize_document_text("  A\r\n\r\n\r\nB ") == "A\n\nB"
