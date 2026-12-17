"""Tests for conservative paragraph reconstruction."""

import unittest

from bettercallrag.ingestion.models import ElementRecord, ElementType
from bettercallrag.ingestion.paragraph_reconstructor import (
    can_reconstruct,
    reconstruct_paragraphs,
)


DOCUMENT_ID = "doc_test"
SECTION_ID = "section_test"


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


def make_visual(element_id, element_type):
    return ElementRecord(
        element_id=element_id,
        document_id=DOCUMENT_ID,
        element_type=element_type,
        page_number=1,
        source_page_index=0,
        block_index=2,
        section_id=SECTION_ID,
    )


class TestCanReconstruct(unittest.TestCase):

    def setUp(self):
        self.first = make_text(
            "text_1",
            "The material properties depend on",
            bbox=(0.10, 0.70, 0.49, 0.80),
        )
        self.second = make_text(
            "text_2",
            "the concentration of nanoparticles in the resin.",
            bbox=(0.51, 0.05, 0.90, 0.20),
            block_index=3,
        )

    def test_valid_column_continuation(self):
        allowed, evidence = can_reconstruct(self.first, self.second)

        self.assertTrue(allowed)
        self.assertIn("incomplete_ending", evidence)
        self.assertIn("lowercase_continuation", evidence)
        self.assertIn("left_to_right_column_transition", evidence)

    def test_different_sections_are_not_merged(self):
        self.second.section_id = "another_section"

        allowed, _ = can_reconstruct(self.first, self.second)

        self.assertFalse(allowed)

    def test_completed_sentence_is_not_merged(self):
        self.first.searchable_text = (
            "The material properties depend on concentration."
        )

        allowed, _ = can_reconstruct(self.first, self.second)

        self.assertFalse(allowed)

    def test_uppercase_continuation_is_not_merged(self):
        self.second.searchable_text = (
            "The concentration of nanoparticles varies."
        )

        allowed, _ = can_reconstruct(self.first, self.second)

        self.assertFalse(allowed)

    def test_different_pages_are_not_merged_yet(self):
        self.second.page_number = 2

        allowed, _ = can_reconstruct(self.first, self.second)

        self.assertFalse(allowed)


class TestReconstructParagraphs(unittest.TestCase):

    def setUp(self):
        self.first = make_text(
            "text_1",
            "The material properties depend on",
            bbox=(0.10, 0.70, 0.49, 0.80),
        )
        self.second = make_text(
            "text_2",
            "the concentration of nanoparticles in the resin.",
            bbox=(0.51, 0.05, 0.90, 0.20),
            block_index=3,
        )

    def test_reconstructs_valid_continuation(self):
        paragraphs = reconstruct_paragraphs([
            self.first,
            self.second,
        ])

        self.assertEqual(len(paragraphs), 1)
        self.assertEqual(
            paragraphs[0].text,
            "The material properties depend on "
            "the concentration of nanoparticles in the resin.",
        )
        self.assertEqual(
            [source.element_id for source in paragraphs[0].source_elements],
            ["text_1", "text_2"],
        )
        self.assertEqual(
            paragraphs[0].reconstruction_method,
            "column_continuation",
        )

    def test_visual_elements_can_appear_between_fragments(self):
        visual_types = [
            ElementType.TABLE,
            ElementType.FIGURE,
            ElementType.CHART,
        ]

        for visual_type in visual_types:
            with self.subTest(visual_type=visual_type):
                visual = make_visual("visual_1", visual_type)

                paragraphs = reconstruct_paragraphs([
                    self.first,
                    visual,
                    self.second,
                ])

                self.assertEqual(len(paragraphs), 1)
                self.assertEqual(
                    len(paragraphs[0].source_elements),
                    2,
                )
                self.assertEqual(
                    paragraphs[0].metadata["intervening_element_ids"],
                    ["visual_1"],
                )

    def test_rejected_continuation_remains_separate(self):
        self.second.section_id = "another_section"

        paragraphs = reconstruct_paragraphs([
            self.first,
            self.second,
        ])

        self.assertEqual(len(paragraphs), 2)
        self.assertEqual(
            [paragraph.reconstruction_method for paragraph in paragraphs],
            ["original", "original"],
        )

    def test_source_provenance_is_preserved(self):
        paragraphs = reconstruct_paragraphs([
            self.first,
            self.second,
        ])

        sources = paragraphs[0].source_elements

        self.assertEqual(sources[0].page_number, 1)
        self.assertEqual(sources[0].source_page_index, 0)
        self.assertEqual(sources[0].block_index, 1)
        self.assertEqual(
            sources[0].bbox,
            self.first.bbox,
        )

    def test_rejected_merge_does_not_claim_visual_intervention(self):
        """A visual should only be recorded when a merge succeeds."""
        self.second.section_id = "another_section"
        visual = make_visual("visual_1", ElementType.CHART)

        paragraphs = reconstruct_paragraphs([
            self.first,
            visual,
            self.second,
        ])

        self.assertEqual(len(paragraphs), 2)
        self.assertEqual(
            paragraphs[0].metadata["intervening_element_ids"],
            [],
        )


if __name__ == "__main__":
    unittest.main()
