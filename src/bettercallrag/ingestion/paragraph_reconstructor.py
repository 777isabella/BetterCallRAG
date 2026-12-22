"""Reconstruct logical paragraphs from normalized document elements."""

import hashlib
import re
from collections import defaultdict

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
    "a", "an", "and", "are", "as", "at", "be", "because", "by",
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
def normalize_page_furniture_text(text: str) -> str:
    """Normalize text for repeated header/footer detection."""
    return re.sub(r"\s+", " ", text).strip().casefold()

def find_repeated_page_furniture(
    elements: list[ElementRecord],
    minimum_pages: int = 3,
) -> set[str]:
    """Find repeated text in narrow page-header/footer regions.

    Repeated text must occur on at least minimum_pages distinct pages.
    Explicit MinerU element classifications are also included.
    """
    occurrences: dict[str, set[int]] = defaultdict(set)

    for element in elements:
        if element.element_type != ElementType.TEXT:
            continue

        if element.page_number is None or element.bbox is None:
            continue

        x0, y0, x1, y1 = element.bbox

        # Only consider narrow regions at the very top or bottom.
        in_header_region = y0 <= 0.05 and y1 <= 0.08
        in_footer_region = y0 >= 0.90 and y1 <= 0.98

        if not (in_header_region or in_footer_region):
            continue

        normalized = normalize_page_furniture_text(
            element.searchable_text
        )

        if normalized:
            occurrences[normalized].add(element.page_number)

    return {
        text
        for text, pages in occurrences.items()
        if len(pages) >= minimum_pages
    }

def is_page_furniture(
    element: ElementRecord,
    repeated_page_furniture: set[str],
) -> bool:
    """Recognize explicit or repeatedly observed page furniture."""
    if element.element_type != ElementType.TEXT:
        return False

    source_type = element.metadata.get("source_block_type")

    if source_type in {"aside_text", "footer", "header"}:
        return True

    if element.bbox is None:
        return False

    _, y0, _, y1 = element.bbox

    in_header_region = y0 <= 0.05 and y1 <= 0.08
    in_footer_region = y0 >= 0.90 and y1 <= 0.98

    if not (in_header_region or in_footer_region):
        return False

    normalized = normalize_page_furniture_text(
        element.searchable_text
    )

    return normalized in repeated_page_furniture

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


def starts_with_continuation(text: str) -> bool:
    """Recognize likely lowercase, citation, or numeric continuations."""

    cleaned = text.lstrip()

    if not cleaned:
        return False

    if cleaned[0].islower():
        return True

    # Citation prefixes, such as [7] or [7, 8].
    if re.match(r"^\[\d+(?:\s*[,;]\s*\d+)*\]", cleaned):
        return True

    # Numeric prefixes, such as "0 wt %" or "0.5 wt %".
    if re.match(r"^\d+(?:\.\d+)?(?=\s|%)", cleaned):
        return True

    return False

def is_et_al_citation_continuation(
    first_text: str,
    second_text: str,
) -> bool:
    """Recognize an author abbreviation followed by a citation marker."""

    return bool(
        re.search(r"\bet\s+al\.\s*$", first_text.strip(), re.IGNORECASE)
        and re.match(r"^\[\d+", second_text.lstrip())
    )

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

    incomplete_ending = has_incomplete_ending(first_text)
    citation_after_et_al = is_et_al_citation_continuation(
        first_text,
        second_text,
    )

    if not incomplete_ending and not citation_after_et_al:
        return False, evidence

    if incomplete_ending:
        evidence.append("incomplete_ending")
    else:
        evidence.append("citation_after_et_al")

    if not starts_with_continuation(second_text):
        return False, evidence

    if second_text.lstrip()[0].islower():
        evidence.append("lowercase_continuation")
    elif second_text.lstrip().startswith("["):
        evidence.append("citation_prefixed_continuation")
    else:
        evidence.append("numeric_continuation")

    if not is_left_to_right_column_transition(first, second):
        return False, evidence

    evidence.append("left_to_right_column_transition")
    return True, evidence

def can_reconstruct_across_pages(
    first: ElementRecord,
    second: ElementRecord,
    intervening_elements: list[ElementRecord] | None = None,
) -> tuple[bool, list[str]]:
    """Determine whether two text fragments may continue across pages."""

    evidence = []
    intervening_elements = intervening_elements or []

    if first.element_type != ElementType.TEXT:
        return False, evidence

    if second.element_type != ElementType.TEXT:
        return False, evidence

    if first.document_id != second.document_id:
        return False, evidence

    if first.section_id is None or first.section_id != second.section_id:
        return False, evidence

    if first.page_number is None or second.page_number is None:
        return False, evidence

    if second.page_number <= first.page_number:
        return False, evidence

    if first.metadata.get("source_block_type") != "text":
        return False, evidence

    if second.metadata.get("source_block_type") != "text":
        return False, evidence

    first_text = first.searchable_text.strip()
    second_text = second.searchable_text.strip()

    if not first_text or not second_text:
        return False, evidence

    incomplete_ending = has_incomplete_ending(first_text)
    citation_after_et_al = is_et_al_citation_continuation(
        first_text,
        second_text,
    )

    if not incomplete_ending and not citation_after_et_al:
        return False, evidence

    if incomplete_ending:
        evidence.append("incomplete_ending")
    else:
        evidence.append("citation_after_et_al")

    if not starts_with_continuation(second_text):
        return False, evidence

    if second_text[0].islower():
        evidence.append("lowercase_continuation")
    elif second_text.startswith("["):
        evidence.append("citation_prefixed_continuation")
    else:
        evidence.append("numeric_continuation")

    evidence.append("cross_page_transition")

    page_gap = second.page_number - first.page_number

    if page_gap > 1:
        expected_pages = set(
            range(first.page_number + 1, second.page_number)
        )

        observed_pages = {
            element.page_number
            for element in intervening_elements
            if element.page_number is not None
        }

        if not expected_pages.issubset(observed_pages):
            return False, evidence

        for element in intervening_elements:
            if element.page_number not in expected_pages:
                return False, evidence

            if element.element_type in INTERVENING_TYPES:
                continue

            source_type = element.metadata.get("source_block_type")

            if (
                element.element_type == ElementType.TEXT
                and source_type in {"aside_text", "footer", "header"}
            ):
                continue

            return False, evidence

        evidence.append("intervening_nonprose_only")

    return True, evidence
    
def can_reconstruct_mineru_continuation(
    first: ElementRecord,
    second: ElementRecord,
    intervening_elements: list[ElementRecord] | None = None,
    repeated_page_furniture: set[str] | None = None,
) -> tuple[bool, list[str]]:
    """Validate an explicit MinerU continuation across page boundaries."""

    evidence: list[str] = []
    intervening_elements = intervening_elements or []
    repeated_page_furniture = repeated_page_furniture or set()
    # MinerU must explicitly identify the second block as a continuation.
    if second.metadata.get("continues_prev") is not True:
        return False, evidence

    if first.element_type != ElementType.TEXT:
        return False, evidence

    if second.element_type != ElementType.TEXT:
        return False, evidence

    if first.document_id != second.document_id:
        return False, evidence

    if first.section_id is None or first.section_id != second.section_id:
        return False, evidence

    if first.page_number is None or second.page_number is None:
        return False, evidence

    # Explicit MinerU continuations may occur on the same page
    # or across consecutive pages, but never on an earlier page.
    if second.page_number < first.page_number:
        return False, evidence

    if second.page_number > first.page_number + 1:
        return False, evidence

    if first.metadata.get("source_block_type") != "text":
        return False, evidence

    if second.metadata.get("source_block_type") != "text":
        return False, evidence

    if not first.searchable_text.strip() or not second.searchable_text.strip():
        return False, evidence

    # Only figures, tables, charts, and recognized page furniture
    # may occur between the two text fragments.
    for element in intervening_elements:
        if element.element_type in INTERVENING_TYPES:
            continue

        source_type = element.metadata.get("source_block_type")

        if is_page_furniture(element, repeated_page_furniture):
            continue

        return False, evidence

    evidence.append("mineru_continues_prev")
    if second.page_number == first.page_number:
        evidence.append("same_page_transition")
    else:
        evidence.append("cross_page_transition")

    if intervening_elements:
        evidence.append("intervening_nonprose_only")

    return True, evidence

def is_page_boundary_pair(
    first: ElementRecord,
    second: ElementRecord,
    elements: list[ElementRecord],
) -> bool:
    """Check whether two fragments occupy the section's page boundaries."""

    def is_ordinary_text(element: ElementRecord) -> bool:
        return (
            element.element_type == ElementType.TEXT
            and element.metadata.get("source_block_type") == "text"
            and element.section_id is not None
        )

    if not is_ordinary_text(first) or not is_ordinary_text(second):
        return False

    if first.section_id != second.section_id:
        return False

    if first.page_number is None or second.page_number is None:
        return False

    source_page_text = [
        element
        for element in elements
        if (
            is_ordinary_text(element)
            and element.page_number == first.page_number
            and element.section_id == first.section_id
        )
    ]

    destination_page_text = [
        element
        for element in elements
        if (
            is_ordinary_text(element)
            and element.page_number == second.page_number
            and element.section_id == second.section_id
        )
    ]

    source_page_text.sort(
        key=lambda element: element.block_index
        if element.block_index is not None else -1
    )

    destination_page_text.sort(
        key=lambda element: element.block_index
        if element.block_index is not None else -1
    )

    if not source_page_text or not destination_page_text:
        return False

    return (
        source_page_text[-1].element_id == first.element_id
        and destination_page_text[0].element_id == second.element_id
    )

def reconstruct_paragraphs(
    elements: list[ElementRecord],
) -> list[ReconstructedParagraph]:
    """Create paragraph representations without modifying source elements.

    Reconstruction behavior:
    - Processes ordinary TEXT elements.
    - Excludes recognized page furniture from reconstructed paragraphs.
    - Allows TABLE, FIGURE, and CHART elements between text fragments.
    - Supports same-page, left-to-right column continuations when
    sufficient textual and geometric evidence is present.
    - Supports explicit MinerU continuations when continues_prev=True
    and all continuation validation checks pass.
    - Preserves source-element provenance for reconstructed paragraphs.
    - Leaves uncertain text fragments separate.
    - Does not modify or delete original parser elements.
    """
    paragraphs: list[ReconstructedParagraph] = []
    repeated_page_furniture = find_repeated_page_furniture(elements)
    index = 0

    while index < len(elements):
        first = elements[index]

        # Skip non-text elements and recognized page furniture.
        # These remain in the original parser output but are not
        # treated as standalone reconstructed paragraphs.
        if first.element_type != ElementType.TEXT:
            index += 1
            continue

        if is_page_furniture(first, repeated_page_furniture):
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
        pending_intervening_elements: list[ElementRecord] = []

        while next_index < len(elements):
            candidate = elements[next_index]

            # Figures, tables, and charts may occur between fragments.
            if candidate.element_type in INTERVENING_TYPES:
                pending_intervening.append(candidate.element_id)
                pending_intervening_elements.append(candidate)
                next_index += 1
                continue

            # Skip explicit or repeatedly observed page furniture.
            if is_page_furniture(candidate, repeated_page_furniture):
                pending_intervening.append(candidate.element_id)
                pending_intervening_elements.append(candidate)
                next_index += 1
                continue

            if candidate.element_type != ElementType.TEXT:
                break

            # Prefer explicit MinerU continuation metadata when present.
            if candidate.metadata.get("continues_prev") is True:
                allowed, evidence = can_reconstruct_mineru_continuation(
                    source_elements[-1],
                    candidate,
                    pending_intervening_elements,
                    repeated_page_furniture,
                )
            else:
                allowed, evidence = can_reconstruct(
                    source_elements[-1],
                    candidate,
                )

            if not allowed:
                break

            intervening_elements.extend(pending_intervening)

            source_elements.append(candidate)
            paragraph_text = (
                paragraph_text.rstrip()
                + " "
                + candidate.searchable_text.lstrip()
            )

            merge_evidence.extend(evidence)
            next_index += 1
            pending_intervening = []
            pending_intervening_elements = []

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
                    "mineru_continuation"
                    if "mineru_continues_prev" in merge_evidence
                    else (
                        "column_continuation"
                        if is_reconstructed
                        else "original"
                    )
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
