from app.schemas.rag import RetrievedChunk

ABSTENTION_ANSWER = "I do not have approved information on this."


def assemble_context(
    chunks: list[RetrievedChunk],
    *,
    max_chars: int = 12000,
) -> tuple[str, list[RetrievedChunk]]:
    """Format active retrieved chunks into XML-delimited untrusted source blocks within budget."""
    if not chunks or max_chars <= 0:
        return "", []

    blocks: list[str] = []
    included: list[RetrievedChunk] = []
    used_chars = len("<source_chunks>\n\n</source_chunks>")

    for chunk in chunks:
        page_attr = f' page="{chunk.page_number}"' if chunk.page_number is not None else ""
        safe_title = chunk.title.replace('"', "'")
        safe_source = chunk.source.replace('"', "'")
        header = (
            f'<source_chunk id="{chunk.chunk_id}" title="{safe_title}" '
            f'source="{safe_source}" version="{chunk.version}"{page_attr}>\n'
        )
        footer = "\n</source_chunk>"
        overhead = len(header) + len(footer) + 1

        if used_chars + overhead >= max_chars:
            break

        remaining = max_chars - used_chars - overhead
        text = chunk.text if len(chunk.text) <= remaining else chunk.text[:remaining].rstrip()
        if not text:
            break

        block = f"{header}{text}{footer}"
        blocks.append(block)
        included.append(chunk)
        used_chars += len(block) + 1

    if not blocks:
        return "", []

    return "<source_chunks>\n" + "\n".join(blocks) + "\n</source_chunks>", included
