"""Models for retrieval-ready document chunks."""

from enum import Enum
from typing import Any

from pydantic import BaseModel, Field


class ChunkType(str, Enum):
    TEXT = "text"
    ABSTRACT = "abstract"
    KEYWORDS = "keywords"
    TABLE = "table"
    FIGURE = "figure"
    CHART = "chart"
    EQUATION = "equation"


class RetrievalChunk(BaseModel):
    """A searchable unit derived from one or more normalized elements."""

    chunk_id: str
    document_id: str

    chunk_type: ChunkType

    # Text prepared for retrieval and eventual embedding.
    text: str

    # Links back to the normalized source elements.
    source_element_ids: list[str] = Field(default_factory=list)

    # Original document page numbers (one-based).
    page_numbers: list[int] = Field(default_factory=list)

    # Section context for filtering and citation display.
    section_id: str | None = None
    section_heading: str | None = None
    section_number: str | None = None

    # Additional source-specific information.
    metadata: dict[str, Any] = Field(default_factory=dict)