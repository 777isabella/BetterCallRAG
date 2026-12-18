"""Convert MinerU middle JSON into normalized document elements."""

import hashlib
import re
from html.parser import HTMLParser
from pathlib import Path
from typing import Any

from bettercallrag.ingestion.models import (
    DocumentRecord,
    ElementRecord,
    ElementType,
    EquationData,
    ReferenceData,
    SectionData,
    SourceFormat,
    TableData,
    VisualData,
)


class TableHTMLParser(HTMLParser):
    """Extract rows and cells from MinerU table HTML."""

    def __init__(self):
        super().__init__()
        self.rows: list[list[str]] = []
        self.current_row: list[str] | None = None
        self.current_cell: list[str] | None = None

    def handle_starttag(self, tag, attrs):
        if tag == "tr":
            self.current_row = []
        elif tag in ("td", "th"):
            self.current_cell = []

    def handle_data(self, data):
        if self.current_cell is not None:
            self.current_cell.append(data)

    def handle_endtag(self, tag):
        if tag in ("td", "th") and self.current_cell is not None:
            value = "".join(self.current_cell).strip()
            if self.current_row is not None:
                self.current_row.append(value)
            self.current_cell = None

        elif tag == "tr" and self.current_row is not None:
            self.rows.append(self.current_row)
            self.current_row = None


def extract_text(value: Any) -> str:
    """Recursively extract readable text without modifying source data."""

    if isinstance(value, str):
        return value

    if isinstance(value, list):
        return " ".join(
            text for item in value
            if (text := extract_text(item))
        )

    if isinstance(value, dict):
        content = extract_text(value.get("content", ""))

        # Preserve hyperlink destinations in searchable text.
        url = value.get("url")
        if url:
            return f"{content} {url}".strip()

        return content

    return ""


def find_nested_item(block: dict, item_type: str) -> dict | None:
    """Find a nested content item by its MinerU type."""

    for item in block.get("content", []):
        if isinstance(item, dict) and item.get("type") == item_type:
            return item

    return None


def get_caption(block: dict, caption_type: str) -> str | None:
    """Extract all matching caption elements in their original order."""

    captions = []

    for item in block.get("content", []):
        if isinstance(item, dict) and item.get("type") == caption_type:
            caption = extract_text(item.get("content", "")).strip()

            if caption:
                captions.append(caption)

    return "\n".join(captions) or None


def parse_table(block: dict) -> TableData:
    """Extract a table while preserving its original HTML."""

    body = find_nested_item(block, "table_body")
    caption = get_caption(block, "table_caption")

    if body is None:
        return TableData(caption=caption)

    raw_html = body.get("content", "")
    parser = TableHTMLParser()
    parser.feed(raw_html)

    rows = parser.rows
    columns = rows[0] if rows else []

    return TableData(
        caption=caption,
        columns=columns,
        rows=rows[1:] if rows else [],
        raw_html=raw_html,
        image_path=body.get("image_path"),
    )


def extract_doi(metadata: dict, pages: list[dict]) -> str | None:
    """Use document metadata first, then look for a DOI in extracted text."""

    document_metadata = metadata.get("document", {})

    if document_metadata.get("doi"):
        return document_metadata["doi"]

    for page in pages:
        for block in page.get("blocks", []):
            text = extract_text(block.get("content", ""))
            match = re.search(
                r"\b10\.\d{4,9}/[-._;()/:A-Z0-9]+\b",
                text,
                re.IGNORECASE,
            )
            if match:
                return match.group(0).rstrip(".,;")

    return None

def classify_front_matter(text: str) -> str | None:
    """Classify recognizable first-page front-matter text."""

    cleaned = text.strip()

    if not cleaned:
        return None

    if re.match(r"^keywords\s*:", cleaned, re.IGNORECASE):
        return "keywords"

    affiliation_pattern = (
        r"\bDepartment\b|\bUniversity\b|\bCollege\b|"
        r"\bInstitute\b|\be-mail\b|\bFellow ASME\b|"
        r"\bMem\. ASME\b"
    )

    if (
        re.search(r"\b[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}\b", cleaned)
        or re.search(affiliation_pattern, cleaned, re.IGNORECASE)
    ):
        return "author_affiliation"

    if (
        len(cleaned) >= 250
        and re.search(r"[.!?]", cleaned)
    ):
        return "abstract"

    return None

def make_id(document_id: str, page_number: int, block_index: int) -> str:
    """Generate a stable ID for an element."""

    raw = f"{document_id}:{page_number}:{block_index}"
    digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]
    return f"el_{digest}"

EMBEDDED_SECTION_RE = re.compile(
    r"^\s*(\d+(?:\.\d+)+)\s+(.+?)\.\s+(.*)$",
    re.DOTALL,
)

def split_embedded_section_heading(text: str):
    """Split a numbered heading and its paragraph from a MinerU text block."""
    match = EMBEDDED_SECTION_RE.match(text)

    if not match:
        return None

    number, heading, paragraph = match.groups()

    return {
        "number": number,
        "heading": heading.strip(),
        "paragraph": paragraph.strip(),
    }

def split_numbered_section_title(text: str):
    """Extract a numbered heading from a MinerU paragraph_title block."""
    match = re.match(
        r"^\s*(\d+(?:\.\d+)*)\s+(.+?)\s*$",
        text,
    )

    if not match:
        return None

    return {
        "number": match.group(1),
        "heading": match.group(2).strip(),
    }


def make_derived_id(
    document_id: str,
    page_number: int,
    block_index: int,
    suffix: str,
) -> str:
    """Generate a stable ID for an element derived from an existing block."""
    raw = f"{document_id}:{page_number}:{block_index}:{suffix}"
    digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]
    return f"el_{digest}"


def parse_mineru_json(
    json_path: str | Path,
    source_filename: str | None = None,
    source_path: str | None = None,
) -> tuple[DocumentRecord, list[ElementRecord]]:
    """Parse MinerU middle JSON into normalized document elements."""

    json_path = Path(json_path)

    import json

    with json_path.open("r", encoding="utf-8") as file:
        data = json.load(file)

    metadata = data.get("metadata", {})
    document_metadata = metadata.get("document", {})
    producer = metadata.get("producer", {})
    pages = data.get("pages", [])

    filename = source_filename or json_path.parent.name

    document_id = hashlib.sha256(
        filename.encode("utf-8")
    ).hexdigest()[:16]

    title = document_metadata.get("title")

    if not title:
        for page in pages:
            for block in page.get("blocks", []):
                if block.get("type") == "doc_title":
                    title = extract_text(block.get("content", ""))
                    break
            if title:
                break

    document = DocumentRecord(
        document_id=f"doc_{document_id}",
        source_filename=filename,
        source_format=SourceFormat.PDF,
        title=title,
        authors=document_metadata.get("authors", []),
        doi=extract_doi(metadata, pages),
        parser_name=producer.get("name", "mineru"),
        parser_version=producer.get("version"),
        source_path=source_path,
        parsed_path=str(json_path.parent),
        metadata={
            "mineru_metadata": metadata,
            "schema": data.get("schema"),
            "schema_version": data.get("schema_version"),
            "is_full_document": data.get("is_full_document"),
            "page_count": document_metadata.get("page_count"),
        },
    )

    elements: list[ElementRecord] = []

    # The most recently active section, used by ordinary content elements.
    current_section_id: str | None = None

    # The latest unnumbered section provides a fallback parent when
    # a numbered heading has no numbered parent in the document.
    current_unumbered_section_id: str | None = None
    root_section_id: str | None = None
    # Maps section numbers to their corresponding Section element IDs.
    section_ids_by_number: dict[str, str] = {}
    first_section_seen = False
    for page in pages:
        page_number = page.get("page_idx", 0) + 1

        for block in page.get("blocks", []):
            block_type = block.get("type", "text")
            block_index = block.get("index", 0)

            element_id = make_id(
                document.document_id,
                page_number,
                block_index,
            )

            content = block.get("content", "")
            searchable_text = extract_text(content).strip()

            element_type = ElementType.TEXT
            section_data = None
            table_data = None
            figure_data = None
            chart_data = None
            equation_data = None
            reference_data = None

            element_section_id = current_section_id
            element_metadata = {
                "source_block_type": block_type,
            }

            # Preserve MinerU's explicit cross-page continuation signal.
            if "continues_prev" in block:
                element_metadata["continues_prev"] = block["continues_prev"]

            # ---------------------------------------------------------
            # Existing section blocks: document title and paragraph title
            # ---------------------------------------------------------
            if block_type in ("doc_title", "paragraph_title"):
                element_type = ElementType.SECTION

                numbered = (
                    split_numbered_section_title(searchable_text)
                    if block_type == "paragraph_title"
                    else None
                )

                if numbered:
                    number = numbered["number"]
                    heading = numbered["heading"]

                    parent_number = (
                        number.rpartition(".")[0]
                        if "." in number
                        else None
                    )

                    if parent_number:
                        parent_id = section_ids_by_number.get(parent_number)

                        if parent_id is None:
                            parent_id = current_unumbered_section_id
                    else:
                        parent_id = root_section_id

                    level = number.count(".") + 1

                    section_data = SectionData(
                        heading=heading,
                        number=number,
                        level=level,
                        parent_section_id=parent_id,
                    )

                    searchable_text = heading
                    element_section_id = parent_id

                    section_ids_by_number[number] = element_id

                    if parent_number is None:
                        current_unumbered_section_id = root_section_id

                    element_metadata["section_number"] = number

                else:
                    heading = searchable_text

                    if block_type == "doc_title":
                        parent_id = None
                        root_section_id = element_id
                    else:
                        parent_id = root_section_id

                    section_data = SectionData(
                        heading=heading,
                        level=1 if block_type == "doc_title" else None,
                        parent_section_id=parent_id,
                    )

                    element_section_id = parent_id
                    current_unumbered_section_id = element_id

                current_section_id = element_id
                if block_type == "paragraph_title":
                    first_section_seen = True

            # ---------------------------------------------------------
            # Embedded numbered headings inside ordinary text blocks
            # ---------------------------------------------------------
            elif block_type == "text":
                # Classify recognizable first-page front matter.
                if page_number == 1 and not first_section_seen:
                    front_matter_role = classify_front_matter(
                        searchable_text
                    )

                    if front_matter_role == "abstract":
                        element_type = ElementType.ABSTRACT
                        element_metadata["front_matter_role"] = "abstract"

                    elif front_matter_role == "keywords":
                        element_type = ElementType.KEYWORDS
                        element_metadata["front_matter_role"] = "keywords"

                    elif front_matter_role == "author_affiliation":
                        element_metadata["front_matter_role"] = (
                            "author_affiliation"
                        )

                embedded = split_embedded_section_heading(
                    searchable_text
                )

                if embedded:
                    number = embedded["number"]
                    heading = embedded["heading"]
                    paragraph = embedded["paragraph"]

                    parent_number = number.rpartition(".")[0]

                    parent_id = section_ids_by_number.get(parent_number)

                    if parent_id is None:
                        parent_id = current_unumbered_section_id

                    derived_section_id = make_derived_id(
                        document.document_id,
                        page_number,
                        block_index,
                        "embedded-section",
                    )

                    section_element = ElementRecord(
                        element_id=derived_section_id,
                        document_id=document.document_id,
                        element_type=ElementType.SECTION,
                        page_number=page_number,
                        source_page_index=page.get("page_idx"),
                        block_index=block_index,
                        bbox=block.get("bbox"),
                        section_id=parent_id,
                        raw_content=block,
                        searchable_text=heading,
                        section=SectionData(
                            heading=heading,
                            number=number,
                            level=number.count(".") + 1,
                            parent_section_id=parent_id,
                        ),
                        metadata={
                            "source_block_type": block_type,
                            "derived_from_embedded_heading": True,
                            "section_number": number,
                        },
                    )

                    # Add the new Section element before its paragraph.
                    elements.append(section_element)

                    section_ids_by_number[number] = derived_section_id
                    current_section_id = derived_section_id
                    first_section_seen = True
                    # Keep the original text element, but index only
                    # the paragraph rather than duplicating its heading.
                    searchable_text = paragraph
                    element_section_id = derived_section_id

            # ---------------------------------------------------------
            # Tables
            # ---------------------------------------------------------
            elif block_type == "table":
                element_type = ElementType.TABLE
                table_data = parse_table(block)

                searchable_text = " ".join(
                    part for part in [
                        table_data.caption or "",
                        " ".join(table_data.columns),
                        " ".join(
                            cell
                            for row in table_data.rows
                            for cell in row
                        ),
                    ] if part
                )

            # ---------------------------------------------------------
            # Figures
            # ---------------------------------------------------------
            elif block_type == "image":
                element_type = ElementType.FIGURE
                body = find_nested_item(block, "image_body")

                figure_data = VisualData(
                    caption=get_caption(block, "image_caption"),
                    image_path=body.get("image_path") if body else None,
                )

                searchable_text = figure_data.caption or ""

            # ---------------------------------------------------------
            # Charts
            # ---------------------------------------------------------
            elif block_type == "chart":
                element_type = ElementType.CHART
                body = find_nested_item(block, "chart_body")

                chart_data = VisualData(
                    caption=get_caption(block, "chart_caption"),
                    image_path=body.get("image_path") if body else None,
                )

                searchable_text = chart_data.caption or ""

            # ---------------------------------------------------------
            # Equations
            # ---------------------------------------------------------
            elif block_type == "equation":
                element_type = ElementType.EQUATION

                expression = (
                    content
                    if isinstance(content, str)
                    else searchable_text
                )

                number_match = re.search(
                    r"\\tag\s*\{\s*([^}]+)\s*\}",
                    expression,
                )

                equation_data = EquationData(
                    original_expression=expression,
                    equation_number=(
                        number_match.group(1)
                        if number_match
                        else None
                    ),
                    image_path=block.get("image_path"),
                )

                searchable_text = expression

            # ---------------------------------------------------------
            # References
            # ---------------------------------------------------------
            elif block_type == "ref_text":
                element_type = ElementType.REFERENCE

                number_match = re.match(
                    r"\s*\[(\d+)\]",
                    searchable_text,
                )

                reference_data = ReferenceData(
                    reference_number=(
                        number_match.group(1)
                        if number_match
                        else None
                    ),
                    raw_citation=searchable_text,
                )

            # Add the original block as its normalized element.
            elements.append(
                ElementRecord(
                    element_id=element_id,
                    document_id=document.document_id,
                    element_type=element_type,
                    page_number=page_number,
                    source_page_index=page.get("page_idx"),
                    block_index=block_index,
                    bbox=block.get("bbox"),
                    section_id=element_section_id,
                    raw_content=block,
                    searchable_text=searchable_text,
                    section=section_data,
                    table=table_data,
                    figure=figure_data,
                    chart=chart_data,
                    equation=equation_data,
                    reference=reference_data,
                    metadata=element_metadata,
                )
            )

    return document, elements