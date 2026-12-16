"""Format-independent document and extracted-element models."""

from datetime import datetime, timezone
from enum import Enum
from typing import Any

from pydantic import BaseModel, Field


class SourceFormat(str, Enum):
    PDF = "pdf"
    DOCX = "docx"
    TXT = "txt"
    HTML = "html"
    MARKDOWN = "markdown"


class ElementType(str, Enum):
    SECTION = "section"
    TEXT = "text"
    ABSTRACT = "abstract"
    KEYWORDS = "keywords"
    TABLE = "table"
    FIGURE = "figure"
    CHART = "chart"
    EQUATION = "equation"
    REFERENCE = "reference"


class DocumentRecord(BaseModel):
    """Metadata describing one original source document."""

    document_id: str
    source_filename: str
    source_format: SourceFormat

    title: str | None = None
    authors: list[str] = Field(default_factory=list)
    doi: str | None = None

    parser_name: str | None = None
    parser_version: str | None = None

    source_path: str | None = None
    parsed_path: str | None = None

    metadata: dict[str, Any] = Field(default_factory=dict)

    created_at: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc)
    )


class SectionData(BaseModel):
    heading: str
    number: str | None = None
    level: int | None = None
    parent_section_id: str | None = None


class TableData(BaseModel):
    caption: str | None = None
    columns: list[str] = Field(default_factory=list)
    rows: list[list[str]] = Field(default_factory=list)

    raw_html: str | None = None
    image_path: str | None = None


class VisualData(BaseModel):
    caption: str | None = None
    image_path: str | None = None


class EquationData(BaseModel):
    original_expression: str
    normalized_expression: str | None = None
    equation_number: str | None = None
    variable_definitions: dict[str, str] = Field(default_factory=dict)
    image_path: str | None = None


class ReferenceData(BaseModel):
    reference_number: str | None = None
    raw_citation: str

    parsed_fields: dict[str, Any] = Field(default_factory=dict)


class ElementRecord(BaseModel):
    """One normalized element extracted from a source document."""

    element_id: str
    document_id: str
    element_type: ElementType

    # Stored as one-based page numbers.
    page_number: int | None = Field(default=None, ge=1)

    # Original parser page index, retained for traceability.
    source_page_index: int | None = Field(default=None, ge=0)

    # Original position within the parser's page block list.
    block_index: int | None = Field(default=None, ge=0)

    # Preserve the original bounding box without assuming a coordinate system.
    bbox: tuple[float, float, float, float] | None = None

    section_id: str | None = None

    # Original extracted representation and text prepared for retrieval.
    raw_content: Any = None
    searchable_text: str = ""

    # Type-specific structured information.
    section: SectionData | None = None
    table: TableData | None = None
    figure: VisualData | None = None
    chart: VisualData | None = None
    equation: EquationData | None = None
    reference: ReferenceData | None = None

    metadata: dict[str, Any] = Field(default_factory=dict)

class ParagraphSource(BaseModel):
    """Provenance for one original element in a reconstructed paragraph."""

    element_id: str
    page_number: int | None = None
    source_page_index: int | None = None
    block_index: int | None = None
    bbox: tuple[float, float, float, float] | None = None
    source_block_type: str | None = None


class ReconstructedParagraph(BaseModel):
    """A logical paragraph reconstructed from normalized source elements."""

    paragraph_id: str
    document_id: str

    text: str

    source_elements: list[ParagraphSource] = Field(
        default_factory=list
    )

    page_numbers: list[int] = Field(
        default_factory=list
    )

    section_id: str | None = None

    reconstruction_method: str = "original"

    metadata: dict[str, Any] = Field(
        default_factory=dict
    )