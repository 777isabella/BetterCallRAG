"""Create retrieval-ready chunks from normalized document elements."""

import hashlib
import re
from typing import Any
from dataclasses import dataclass

from bettercallrag.ingestion.models import (
    DocumentRecord,
    ElementRecord,
    ElementType,
    ReconstructedParagraph,
)
from bettercallrag.indexing.chunks import ChunkType, RetrievalChunk
from bettercallrag.ingestion.paragraph_reconstructor import (
    reconstruct_paragraphs,
)

@dataclass
class _TextUnit:
    """A logical paragraph backed by one or more original elements."""

    elements: list[ElementRecord]
    text: str
    reconstruction_method: str = "original"
    reconstruction_metadata: dict[str, Any] | None = None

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

def _is_excluded_text(element: ElementRecord) -> bool:
    """Identify text elements excluded by the existing retrieval policy."""
    source_type = element.metadata.get("source_block_type")

    if source_type in {"header", "footer", "page_footnote"}:
        return True

    if element.metadata.get("front_matter_role") == "author_affiliation":
        return True

    text = element.searchable_text.strip()

    if (
        source_type == "aside_text"
        and re.search(
            r"\bdownloaded\s+from\b.*\bby\b.*\buser\s+on\b",
            text,
            flags=re.IGNORECASE,
        )
    ):
        return True

    return not text


def _paragraph_metadata(
    paragraph: ReconstructedParagraph,
) -> dict[str, Any]:
    """Extract reconstruction evidence for retrieval chunk metadata."""
    return {
        "paragraph_id": paragraph.paragraph_id,
        "reconstruction_method": paragraph.reconstruction_method,
        "merge_evidence": paragraph.metadata.get(
            "merge_evidence", []
        ),
        "intervening_element_ids": paragraph.metadata.get(
            "intervening_element_ids", []
        ),
        "source_element_ids": [
            source.element_id
            for source in paragraph.source_elements
        ],
    }


def _build_ordered_text_stream(
    elements: list[ElementRecord],
) -> list[_TextUnit | ElementRecord]:
    """Reconstruct logical paragraphs while retaining original element order.

    Reconstructed text is emitted at its first source element. Intervening
    tables, figures, and charts remain in the original stream as independent
    elements. Later source fragments consumed by reconstruction are skipped.
    """
    paragraphs = reconstruct_paragraphs(elements)

    elements_by_id = {
        element.element_id: element
        for element in elements
    }

    paragraphs_by_first_id: dict[str, ReconstructedParagraph] = {}
    consumed_source_ids: set[str] = set()

    for paragraph in paragraphs:
        if not paragraph.source_elements:
            continue

        source_ids = [
            source.element_id
            for source in paragraph.source_elements
        ]

        first_id = source_ids[0]

        paragraphs_by_first_id[first_id] = paragraph
        consumed_source_ids.update(source_ids[1:])

    stream: list[_TextUnit | ElementRecord] = []

    for element in elements:
        if element.element_type != ElementType.TEXT:
            stream.append(element)
            continue

        # This original text element was already incorporated into an
        # earlier reconstructed paragraph.
        if element.element_id in consumed_source_ids:
            continue

        paragraph = paragraphs_by_first_id.get(element.element_id)

        if paragraph is None:
            # The reconstructor may intentionally omit certain text blocks,
            # such as aside text. Preserve them here so the existing
            # retrieval filtering policy remains responsible for exclusion.
            stream.append(_TextUnit(
                elements=[element],
                text=element.searchable_text.strip(),
            ))
            continue

        source_elements = [
            elements_by_id[source.element_id]
            for source in paragraph.source_elements
            if source.element_id in elements_by_id
        ]

        # If a reconstructed paragraph contains an element excluded by the
        # existing retrieval policy, do not silently merge it with other
        # elements. Restore the eligible elements individually instead.
        if (
            len(source_elements) != len(paragraph.source_elements)
            or any(_is_excluded_text(source) for source in source_elements)
        ):
            for source in source_elements:
                if not _is_excluded_text(source):
                    stream.append(_TextUnit(
                        elements=[source],
                        text=source.searchable_text.strip(),
                    ))
            continue

        stream.append(_TextUnit(
            elements=source_elements,
            text=paragraph.text,
            reconstruction_method=paragraph.reconstruction_method,
            reconstruction_metadata=_paragraph_metadata(paragraph),
        ))

    return stream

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
    elements: list[_TextUnit],
    tokenizer: Any,
    sections: dict[str, ElementRecord],
    target_tokens: int,
    max_tokens: int,
    min_combine_tokens: int,
) -> list[RetrievalChunk]:
    """Combine short logical paragraphs without crossing sections."""
    chunks: list[RetrievalChunk] = []
    pending: list[_TextUnit] = []
    pending_text: list[str] = []

    def flatten_elements(units: list[_TextUnit]) -> list[ElementRecord]:
        """Recover original source elements without duplicate IDs."""
        flattened: list[ElementRecord] = []
        seen: set[str] = set()

        for unit in units:
            for element in unit.elements:
                if element.element_id not in seen:
                    flattened.append(element)
                    seen.add(element.element_id)

        return flattened

    def reconstruction_metadata(
        units: list[_TextUnit],
    ) -> dict[str, Any]:
        """Collect paragraph-level reconstruction information."""
        reconstructed = [
            unit.reconstruction_metadata
            for unit in units
            if unit.reconstruction_metadata is not None
        ]

        metadata: dict[str, Any] = {}

        if reconstructed:
            metadata["paragraphs"] = reconstructed

        if len(units) == 1 and units[0].reconstruction_metadata is not None:
            metadata.update({
                "reconstruction_method": (
                    units[0].reconstruction_method
                ),
                "merge_evidence": (
                    units[0].reconstruction_metadata["merge_evidence"]
                ),
                "intervening_element_ids": (
                    units[0].reconstruction_metadata[
                        "intervening_element_ids"
                    ]
                ),
            })

        return metadata

    def flush_pending() -> None:
        nonlocal pending, pending_text

        if not pending:
            return

        source_elements = flatten_elements(pending)
        text = "\n\n".join(pending_text)

        metadata = {
            "chunking_method": (
                "combined_paragraphs"
                if len(pending) > 1
                else "single_paragraph"
            ),
            "paragraph_count": len(pending),
            "source_block_types": [
                element.metadata.get("source_block_type")
                for element in source_elements
            ],
        }

        metadata.update(reconstruction_metadata(pending))

        chunks.append(make_chunk(
            document,
            source_elements,
            ChunkType.TEXT,
            text,
            sections,
            metadata=metadata,
        ))

        pending = []
        pending_text = []

    for unit in elements:
        if not unit.elements:
            continue

        source_elements = unit.elements

        if any(_is_excluded_text(element) for element in source_elements):
            continue

        text = unit.text.strip()

        if not text:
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
                metadata = {
                    "chunking_method": method,
                    "paragraph_count": 1,
                    "source_block_types": [
                        element.metadata.get("source_block_type")
                        for element in source_elements
                    ],
                }

                metadata.update(reconstruction_metadata([unit]))

                chunks.append(make_chunk(
                    document,
                    source_elements,
                    ChunkType.TEXT,
                    piece,
                    sections,
                    segment=f"text-{index}",
                    metadata=metadata,
                ))

            continue

        # Only combine paragraphs with matching section context.
        if (
            pending
            and pending[0].elements[0].section_id
            != source_elements[0].section_id
        ):
            flush_pending()

        candidate = "\n\n".join(pending_text + [text])

        if (
            pending
            and count_tokens(candidate, tokenizer) > max_tokens
        ):
            flush_pending()

        pending.append(unit)
        pending_text.append(text)

        if (
            count_tokens("\n\n".join(pending_text), tokenizer)
            >= target_tokens
        ):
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
    text_units: list[_TextUnit] = []

    def flush_text() -> None:
        nonlocal text_units

        if text_units:
            chunks.extend(build_text_chunks(
                document,
                text_units,
                tokenizer,
                sections,
                target_tokens,
                max_tokens,
                min_combine_tokens,
            ))
            text_units = []

    # Reconstruct logical paragraphs before retrieval chunking.
    ordered_stream = _build_ordered_text_stream(elements)

    for item in ordered_stream:

        if isinstance(item, _TextUnit):
            text_units.append(item)
            continue

        element = item
        kind = element.element_type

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
