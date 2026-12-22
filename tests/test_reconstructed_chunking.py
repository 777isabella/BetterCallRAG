import unittest
from types import SimpleNamespace

from bettercallrag.ingestion.models import (
    DocumentRecord,
    ElementRecord,
    ElementType,
    SourceFormat,
)
from bettercallrag.indexing.chunker import build_retrieval_chunks


DOCUMENT_ID = "doc_reconstruction_test"
SECTION_ID = "section_methods"


class TestTokenizer:
    """Small tokenizer substitute for isolated chunker tests."""

    def encode(self, text):
        tokens = text.split()
        return SimpleNamespace(ids=tokens)

    def decode(self, token_ids):
        return " ".join(token_ids)


def make_document():
    return DocumentRecord(
        document_id=DOCUMENT_ID,
        source_filename="reconstruction_test.pdf",
        source_format=SourceFormat.PDF,
    )


def make_text(
    element_id,
    text,
    *,
    page=1,
    section=SECTION_ID,
    bbox=(0.10, 0.70, 0.49, 0.80),
    block_index=1,
):
    return ElementRecord(
        element_id=element_id,
        document_id=DOCUMENT_ID,
        element_type=ElementType.TEXT,
        page_number=page,
        source_page_index=page - 1,
        block_index=block_index,
        bbox=bbox,
        section_id=section,
        searchable_text=text,
        metadata={"source_block_type": "text"},
    )


def make_visual(element_id, element_type, *, page=1, block_index=2):
    return ElementRecord(
        element_id=element_id,
        document_id=DOCUMENT_ID,
        element_type=element_type,
        page_number=page,
        source_page_index=page - 1,
        block_index=block_index,
        section_id=SECTION_ID,
        searchable_text="Test visual content",
    )


class TestReconstructedChunking(unittest.TestCase):

    def setUp(self):
        self.document = make_document()
        self.tokenizer = TestTokenizer()

    def build(self, elements, **kwargs):
        return build_retrieval_chunks(
            self.document,
            elements,
            self.tokenizer,
            **kwargs,
        )

    def text_chunks(self, chunks):
        return [chunk for chunk in chunks if chunk.chunk_type.value == "text"]

    def test_valid_column_continuation_becomes_one_text_chunk(self):
        first = make_text(
            "text_1",
            "The proposed method improves retrieval performance because",
            block_index=1,
        )
        second = make_text(
            "text_2",
            "the model combines dense and sparse representations.",
            bbox=(0.51, 0.10, 0.90, 0.20),
            block_index=2,
        )

        chunks = self.build(
            [first, second],
            min_combine_tokens=1,
        )
        text_chunks = self.text_chunks(chunks)

        self.assertEqual(len(text_chunks), 1)
        self.assertIn("because", text_chunks[0].text)
        self.assertIn("the model combines", text_chunks[0].text)
        self.assertEqual(
            text_chunks[0].source_element_ids,
            ["text_1", "text_2"],
        )

    def test_rejected_continuation_keeps_text_fragments_separate(self):
        first = make_text(
            "text_1",
            "This paragraph describes the experimental setup in considerable detail, including the experimental conditions and measurement procedures used throughout the study.",
            block_index=1,
        )
        second = make_text(
            "text_2",
            "A completely separate paragraph describes the results, including the observed measurements, statistical comparisons, and interpretation of the experimental findings.",
            bbox=(0.51, 0.10, 0.90, 0.20),
            block_index=2,
        )

        chunks = self.build(
            [first, second],
            min_combine_tokens=1,
        )
        text_chunks = self.text_chunks(chunks)

        self.assertEqual(len(text_chunks), 2)
        self.assertNotEqual(text_chunks[0].text, text_chunks[1].text)

    def test_intervening_table_remains_an_independent_chunk(self):
        first = make_text(
            "text_1",
            "The measured values are summarized in the following table because",
            block_index=1,
        )
        table = make_visual(
            "table_1",
            ElementType.TABLE,
            block_index=2,
        )
        second = make_text(
            "text_2",
            "the results demonstrate a consistent improvement.",
            bbox=(0.51, 0.10, 0.90, 0.20),
            block_index=3,
        )

        chunks = self.build([first, table, second])

        text_chunks = self.text_chunks(chunks)
        table_chunks = [
            chunk for chunk in chunks
            if chunk.chunk_type.value == "table"
        ]

        self.assertEqual(len(text_chunks), 1)
        self.assertIn("because", text_chunks[0].text)
        self.assertIn("the results", text_chunks[0].text)
        self.assertEqual(
            text_chunks[0].source_element_ids,
            ["text_1", "text_2"],
        )
        self.assertEqual(len(table_chunks), 1)
        self.assertEqual(table_chunks[0].source_element_ids, ["table_1"])

    def test_reconstructed_chunk_preserves_source_provenance(self):
        first = make_text(
            "text_1",
            "The proposed architecture is effective because",
            page=1,
            block_index=1,
        )
        second = make_text(
            "text_2",
            "it combines multiple retrieval strategies.",
            page=1,
            bbox=(0.51, 0.10, 0.90, 0.20),
            block_index=2,
        )

        chunks = self.build(
            [first, second],
            min_combine_tokens=1,
        )
        text_chunks = self.text_chunks(chunks)

        self.assertEqual(len(text_chunks), 1)

        chunk = text_chunks[0]

        self.assertEqual(
            chunk.source_element_ids,
            ["text_1", "text_2"],
        )
        self.assertEqual(chunk.page_numbers, [1])


    def test_intervening_figure_remains_an_independent_chunk(self):
        first = make_text(
            "text_1",
            "The proposed architecture consists of several components because",
            block_index=1,
        )
        figure = make_visual(
            "figure_1",
            ElementType.FIGURE,
            block_index=2,
        )
        second = make_text(
            "text_2",
            "each component performs a specialized retrieval operation.",
            bbox=(0.51, 0.10, 0.90, 0.20),
            block_index=3,
        )

        chunks = self.build([first, figure, second])

        text_chunks = self.text_chunks(chunks)
        figure_chunks = [
            chunk for chunk in chunks
            if chunk.chunk_type.value == "figure"
        ]

        self.assertEqual(len(text_chunks), 1)
        self.assertIn("because", text_chunks[0].text)
        self.assertIn("each component", text_chunks[0].text)
        self.assertEqual(
            text_chunks[0].source_element_ids,
            ["text_1", "text_2"],
        )
        self.assertEqual(len(figure_chunks), 1)
        self.assertEqual(
            figure_chunks[0].source_element_ids,
            ["figure_1"],
        )

    def test_reconstruction_does_not_cross_section_boundaries(self):
        first = make_text(
            "text_1",
            "The proposed method improves retrieval performance because",
            section=SECTION_ID,
            block_index=1,
        )
        second = make_text(
            "text_2",
            "the model combines dense and sparse representations.",
            section="section_results",
            bbox=(0.51, 0.10, 0.90, 0.20),
            block_index=2,
        )

        chunks = self.build(
            [first, second],
            min_combine_tokens=1,
        )

        text_chunks = self.text_chunks(chunks)

        self.assertEqual(len(text_chunks), 2)
        self.assertEqual(
            text_chunks[0].source_element_ids,
            ["text_1"],
        )
        self.assertEqual(
            text_chunks[1].source_element_ids,
            ["text_2"],
        )


if __name__ == "__main__":
    unittest.main()
