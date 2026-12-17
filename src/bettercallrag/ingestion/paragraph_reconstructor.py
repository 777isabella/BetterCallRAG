"""Reconstruct logical paragraphs from normalized document elements."""

import hashlib
import re

from bettercallrag.ingestion.models import (
    ElementRecord,
    ElementType,
    ParagraphSource,
    ReconstructedParagraph,
)


# Only these element types may appear between two text fragments.
# They remain independent elements in the normalized document.
INTERVENING_TYPES = {
    ElementType.TABLE,
    ElementType.FIGURE,
    ElementType.CHART,
}

# Endings that strongly suggest the sentence is incomplete.
INCOMPLETE_ENDINGS = {
    "a", "an", "and", "are", "as", "at", "be", "by",
    "for", "from", "has", "have", "in", "into", "is",
    "it", "of", "on", "or", "not", "that", "the", "their",
    "to", "was", "were", "which", "will", "with",
}


def make_paragraph_id(
    document_id: str,
    source_ids: list[str],
) -> str:
    """Create a deterministic paragraph ID."""
    identity = "|".join([document_id, *source_ids])
    digest = hashlib.sha256(
        identity.encode("utf-8")
    ).hexdigest()[:16]

    return f"para_{digest}"


def make_paragraph_source(
    element: ElementRecord,
) -> ParagraphSource:
    """Preserve the provenance of an original text element."""
    return ParagraphSource(
        element_id=element.element_id,
        page_number=element.page_number,
        source_page_index=element.source_page_index,
        block_index=element.block_index,
        bbox=element.bbox,
        source_block_type=element.metadata.get(
            "source_block_type"
        ),
    )


def has_incomplete_ending(text: str) -> bool:
    """Check whether a text fragment appears to end mid-sentence."""
    cleaned = text.strip()

    if not cleaned:
        return False

    # Terminal punctuation suggests a completed sentence.
    if re.search(r"[.!?;:][\"')\]]*$", cleaned):
        return False

    last_word = re.findall(r"[A-Za-z]+", cleaned)

    if not last_word:
        return False

    return last_word[-1].lower() in INCOMPLETE_ENDINGS


def starts_with_lowercase(text: str) -> bool:
    """Check whether a continuation begins with a lowercase letter."""
    cleaned = text.lstrip()

    return bool(cleaned) and cleaned[0].islower()


def is_left_to_right_column_transition(
    first: ElementRecord,
    second: ElementRecord,
) -> bool:
    """Check for a transition from the lower left column to the right."""
    if first.bbox is None or second.bbox is None:
        return False

    first_x0, first_y0, first_x1, first_y1 = first.bbox
    second_x0, second_y0, second_x1, second_y1 = second.bbox

    # This initial rule is specific to the two-column layout
    # observed in our test paper.
    left_column = first_x0 < 0.5 and first_x1 <= 0.5
    right_column = second_x0 >= 0.5

    # MinerU's normalized Y coordinates increase downward.
    moves_up = second_y0 < first_y0

    return left_column and right_column and moves_up


def can_reconstruct(
    first: ElementRecord,
    second: ElementRecord,
) -> tuple[bool, list[str]]:
    """Determine whether two text elements form a paragraph continuation."""
    evidence: list[str] = []

    if first.element_type != ElementType.TEXT:
        return False, evidence

    if second.element_type != ElementType.TEXT:
        return False, evidence

    if first.document_id != second.document_id:
        return False, evidence

    if first.section_id is None:
        return False, evidence

    if first.section_id != second.section_id:
        return False, evidence

    if first.page_number is None or first.page_number != second.page_number:
        return False, evidence

    # Limit the first version to ordinary MinerU text blocks.
    if first.metadata.get("source_block_type") != "text":
        return False, evidence

    if second.metadata.get("source_block_type") != "text":
        return False, evidence

    first_text = first.searchable_text.strip()
    second_text = second.searchable_text.strip()

    if not first_text or not second_text:
        return False, evidence

    if not has_incomplete_ending(first_text):
        return False, evidence

    evidence.append("incomplete_ending")

    if not starts_with_lowercase(second_text):
        return False, evidence

    evidence.append("lowercase_continuation")

    if not is_left_to_right_column_transition(first, second):
        return False, evidence

    evidence.append("left_to_right_column_transition")

    return True, evidence


def reconstruct_paragraphs(
    elements: list[ElementRecord],
) -> list[ReconstructedParagraph]:
    """Create paragraph representations without modifying source elements.

    Initial implementation:
    - Processes TEXT elements.
    - Allows TABLE, FIGURE, and CHART elements between fragments.
    - Reconstructs only same-page, left-to-right column continuations.
    - Preserves original element provenance.
    - Leaves uncertain cases separate.
    """
    paragraphs: list[ReconstructedParagraph] = []

    index = 0

    while index < len(elements):
        first = elements[index]

        if first.element_type != ElementType.TEXT:
            index += 1
            continue

        source_elements = [first]
        paragraph_text = first.searchable_text.strip()
        merge_evidence: list[str] = []
        intervening_elements: list[str] = []

        next_index = index + 1
        pending_intervening: list[str] = []
        # Look past permitted non-text elements, but do not cross
        # another text block or a section boundary.
        while next_index < len(elements):
            candidate = elements[next_index]

            if candidate.element_type in INTERVENING_TYPES:
                pending_intervening.append(candidate.element_id)
                next_index += 1
                continue

            if candidate.element_type != ElementType.TEXT:
                break

            allowed, evidence = can_reconstruct(
                source_elements[-1],
                candidate,
            )

            if not allowed:
                break

            intervening_elements.extend(pending_intervening)
            pending_intervening = []

            source_elements.append(candidate)
            paragraph_text = (
                paragraph_text.rstrip()
                + " "
                + candidate.searchable_text.lstrip()
            )

            merge_evidence.extend(evidence)
            next_index += 1

        source_ids = [
            element.element_id
            for element in source_elements
        ]

        page_numbers = list(dict.fromkeys(
            element.page_number
            for element in source_elements
            if element.page_number is not None
        ))

        is_reconstructed = len(source_elements) > 1

        paragraphs.append(
            ReconstructedParagraph(
                paragraph_id=make_paragraph_id(
                    first.document_id,
                    source_ids,
                ),
                document_id=first.document_id,
                text=paragraph_text,
                source_elements=[
                    make_paragraph_source(element)
                    for element in source_elements
                ],
                page_numbers=page_numbers,
                section_id=first.section_id,
                reconstruction_method=(
                    "column_continuation"
                    if is_reconstructed
                    else "original"
                ),
                metadata={
                    "source_element_count": len(source_elements),
                    "merge_evidence": list(dict.fromkeys(
                        merge_evidence
                    )),
                    "intervening_element_ids": intervening_elements,
                },
            )
        )

        index = next_index

    return paragraphs
