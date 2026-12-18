"""Create retrieval-ready chunks from normalized document elements."""

import hashlib
import re
from typing import Any

from bettercallrag.ingestion.models import (
    DocumentRecord,
    ElementRecord,
    ElementType,
)
from bettercallrag.indexing.chunks import ChunkType, RetrievalChunk


def count_tokens(text: str, tokenizer: Any) -> int:
    """Count tokens, including special tokens used by the embedding model."""
    return len(tokenizer.encode(text).ids)


def make_chunk_id(
    document_id: str,
    chunk_type: ChunkType,
    source_ids: list[str],
    segment: str = "",
) -> str:
    """Create a deterministic ID for a retrieval chunk."""
    identity = "|".join([
        document_id,
        chunk_type.value,
        *source_ids,
        segment,
    ])
    digest = hashlib.sha256(identity.encode("utf-8")).hexdigest()[:16]
    return f"chk_{digest}"


def ordered_unique(values: list[int]) -> list[int]:
    """Remove duplicates while preserving order."""
    return list(dict.fromkeys(values))


def section_context(
    element: ElementRecord,
    sections: dict[str, ElementRecord],
) -> tuple[str | None, str | None]:
    """Resolve a chunk's section heading and number."""
    if not element.section_id:
        return None, None

    section = sections.get(element.section_id)
    if section is None or section.section is None:
        return None, None

    return section.section.heading, section.section.number


def make_chunk(
    document: DocumentRecord,
    elements: list[ElementRecord],
    chunk_type: ChunkType,
    text: str,
    sections: dict[str, ElementRecord],
    segment: str = "",
    metadata: dict[str, Any] | None = None,
) -> RetrievalChunk:
    """Build a chunk while preserving source provenance."""
    first = elements[0]
    heading, number = section_context(first, sections)

    return RetrievalChunk(
        chunk_id=make_chunk_id(
            document.document_id,
            chunk_type,
            [element.element_id for element in elements],
            segment,
        ),
        document_id=document.document_id,
        chunk_type=chunk_type,
        text=text,
        source_element_ids=[
            element.element_id for element in elements
        ],
        page_numbers=ordered_unique([
            element.page_number
            for element in elements
            if element.page_number is not None
        ]),
        section_id=first.section_id,
        section_heading=heading,
        section_number=number,
        metadata=metadata or {},
    )


def split_oversized_text(
    text: str,
    tokenizer: Any,
    max_tokens: int,
) -> list[tuple[str, str]]:
    """Split oversized prose at sentence boundaries when possible.

    Returns (text, method) pairs. Token splitting is a last resort for
    sentences that individually exceed the limit.
    """
    if count_tokens(text, tokenizer) <= max_tokens:
        return [(text, "paragraph")]

    sentences = re.split(r"(?<=[.!?])\s+", text.strip())
    pieces: list[tuple[str, str]] = []
    current: list[str] = []

    for sentence in sentences:
        sentence = sentence.strip()
        if not sentence:
            continue

        candidate = " ".join(current + [sentence])

        if count_tokens(candidate, tokenizer) <= max_tokens:
            current.append(sentence)
            continue

        if current:
            pieces.append((" ".join(current), "sentence_split"))
            current = []

        if count_tokens(sentence, tokenizer) <= max_tokens:
            current.append(sentence)
            continue

        # Last resort: split a sentence into token-sized pieces.
        token_ids = tokenizer.encode(
            sentence,
            add_special_tokens=False,
        ).ids

        special_token_count = (
            count_tokens("", tokenizer)
        )
        content_limit = max(1, max_tokens - special_token_count)

        for start in range(0, len(token_ids), content_limit):
            token_piece = tokenizer.decode(
                token_ids[start:start + content_limit]
            )
            pieces.append((token_piece, "token_fallback"))

    if current:
        pieces.append((" ".join(current), "sentence_split"))

    return pieces


def build_text_chunks(
    document: DocumentRecord,
    elements: list[ElementRecord],
    tokenizer: Any,
    sections: dict[str, ElementRecord],
    target_tokens: int,
    max_tokens: int,
    min_combine_tokens: int,
) -> list[RetrievalChunk]:
    """Combine short neighboring paragraphs without crossing sections."""
    chunks: list[RetrievalChunk] = []
    pending: list[ElementRecord] = []
    pending_text: list[str] = []

    def flush_pending() -> None:
        nonlocal pending, pending_text

        if not pending:
            return

        text = "\n\n".join(pending_text)

        chunks.append(make_chunk(
            document,
            pending,
            ChunkType.TEXT,
            text,
            sections,
            metadata={
                "chunking_method": (
                    "combined_paragraphs"
                    if len(pending) > 1
                    else "single_paragraph"
                ),
                "paragraph_count": len(pending),
                "source_block_types": [
                    item.metadata.get("source_block_type")
                    for item in pending
                ],
            },
        ))

        pending = []
        pending_text = []

    for element in elements:
        if element.element_type != ElementType.TEXT:
            flush_pending()
            continue

        # Exclude non-content text blocks.
        source_type = element.metadata.get("source_block_type")

        if source_type in {"header", "footer", "page_footnote"}:
            continue

        if element.metadata.get("front_matter_role") == "author_affiliation":
            continue

        text = element.searchable_text.strip()
        if not text:
            continue

        # Exclude publisher PDF download notices from retrieval.
        if (
            source_type == "aside_text"
            and re.search(
                r"\bdownloaded\s+from\b.*\bby\b.*\buser\s+on\b",
                text,
                flags=re.IGNORECASE,
            )
        ):
            continue

        token_count = count_tokens(text, tokenizer)

        # Meaningful paragraphs stay independent.
        if token_count >= min_combine_tokens:
            flush_pending()

            pieces = split_oversized_text(
                text,
                tokenizer,
                max_tokens,
            )

            for index, (piece, method) in enumerate(pieces):
                chunks.append(make_chunk(
                    document,
                    [element],
                    ChunkType.TEXT,
                    piece,
                    sections,
                    segment=f"text-{index}",
                    metadata={
                        "chunking_method": method,
                        "paragraph_count": 1,
                        "source_block_types": [source_type],
                    },
                ))
            continue

        # Only combine paragraphs with matching section context.
        if pending and pending[0].section_id != element.section_id:
            flush_pending()

        candidate = "\n\n".join(pending_text + [text])

        if (
            pending
            and count_tokens(candidate, tokenizer) > max_tokens
        ):
            flush_pending()

        pending.append(element)
        pending_text.append(text)

        if count_tokens("\n\n".join(pending_text), tokenizer) >= target_tokens:
            flush_pending()

    flush_pending()
    return chunks


def build_table_chunks(
    document: DocumentRecord,
    element: ElementRecord,
    tokenizer: Any,
    sections: dict[str, ElementRecord],
    target_tokens: int,
    max_tokens: int,
) -> list[RetrievalChunk]:
    """Create table chunks grouped by complete rows."""
    table = element.table
    if table is None:
        return []

    caption = table.caption or "Untitled table"
    header = " | ".join(table.columns)

    prefix = (
        f"{caption}\n"
        f"Columns: {header}\n"
        "Rows:"
    )

    chunks: list[RetrievalChunk] = []
    pending_rows: list[tuple[int, str]] = []

    def render(rows: list[tuple[int, str]]) -> str:
        row_text = "\n".join(
            f"{row_number}. {row}"
            for row_number, row in rows
        )
        return f"{prefix}\n{row_text}"

    def flush_rows() -> None:
        nonlocal pending_rows

        if not pending_rows:
            return

        text = render(pending_rows)
        start_row = pending_rows[0][0]
        end_row = pending_rows[-1][0]

        chunks.append(make_chunk(
            document,
            [element],
            ChunkType.TABLE,
            text,
            sections,
            segment=f"rows-{start_row}-{end_row}",
            metadata={
                "chunking_method": "table_row_groups",
                "table_caption": caption,
                "row_start": start_row,
                "row_end": end_row,
                "total_table_rows": len(table.rows),
                "column_names": table.columns,
                "oversized": count_tokens(text, tokenizer) > max_tokens,
            },
        ))

        pending_rows = []

    for row_number, row in enumerate(table.rows, start=1):
        row_text = " | ".join(row)
        candidate_rows = pending_rows + [(row_number, row_text)]
        candidate_text = render(candidate_rows)
        candidate_tokens = count_tokens(candidate_text, tokenizer)

        if (
            pending_rows
            and (
                candidate_tokens > max_tokens
                or count_tokens(render(pending_rows), tokenizer)
                >= target_tokens
            )
        ):
            flush_rows()

        pending_rows.append((row_number, row_text))

        # An individually oversized row is preserved and flagged.
        if count_tokens(render(pending_rows), tokenizer) > max_tokens:
            flush_rows()

    flush_rows()
    return chunks


def build_retrieval_chunks(
    document: DocumentRecord,
    elements: list[ElementRecord],
    tokenizer: Any,
    target_tokens: int = 350,
    max_tokens: int = 450,
    min_combine_tokens: int = 100,
) -> list[RetrievalChunk]:
    """Convert normalized elements into retrieval-ready chunks."""
    if not 0 < min_combine_tokens <= target_tokens <= max_tokens:
        raise ValueError(
            "Expected 0 < min_combine_tokens <= target_tokens <= max_tokens"
        )

    if any(
        element.document_id != document.document_id
        for element in elements
    ):
        raise ValueError("All elements must belong to the supplied document.")

    sections = {
        element.element_id: element
        for element in elements
        if element.element_type == ElementType.SECTION
    }

    chunks: list[RetrievalChunk] = []
    text_elements: list[ElementRecord] = []

    def flush_text() -> None:
        nonlocal text_elements

        if text_elements:
            chunks.extend(build_text_chunks(
                document,
                text_elements,
                tokenizer,
                sections,
                target_tokens,
                max_tokens,
                min_combine_tokens,
            ))
            text_elements = []

    for element in elements:
        kind = element.element_type

        if kind == ElementType.TEXT:
            text_elements.append(element)
            continue

        flush_text()

        if kind in (ElementType.SECTION, ElementType.REFERENCE):
            continue

        if kind == ElementType.ABSTRACT:
            chunk_type = ChunkType.ABSTRACT
            text = element.searchable_text.strip()

        elif kind == ElementType.KEYWORDS:
            chunk_type = ChunkType.KEYWORDS
            text = element.searchable_text.strip()

        elif kind == ElementType.TABLE:
            chunks.extend(build_table_chunks(
                document,
                element,
                tokenizer,
                sections,
                target_tokens,
                max_tokens,
            ))
            continue

        elif kind == ElementType.FIGURE:
            chunk_type = ChunkType.FIGURE
            text = element.searchable_text.strip()

        elif kind == ElementType.CHART:
            chunk_type = ChunkType.CHART
            text = element.searchable_text.strip()

        elif kind == ElementType.EQUATION:
            chunk_type = ChunkType.EQUATION
            text = element.searchable_text.strip()

        else:
            continue

        if not text:
            continue

        chunks.append(make_chunk(
            document,
            [element],
            chunk_type,
            text,
            sections,
            metadata={
                "chunking_method": "single_element",
                "source_block_type": element.metadata.get(
                    "source_block_type"
                ),
            },
        ))

    flush_text()

    return chunks
