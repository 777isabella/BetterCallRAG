"""Tests for conservative paragraph reconstruction."""

import unittest

from bettercallrag.ingestion.models import ElementRecord, ElementType
from bettercallrag.ingestion.paragraph_reconstructor import (
    can_reconstruct,
    can_reconstruct_across_pages,
    reconstruct_paragraphs,
    starts_with_continuation,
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


def make_visual(element_id, element_type, page=1):
    return ElementRecord(
        element_id=element_id,
        document_id=DOCUMENT_ID,
        element_type=element_type,
        page_number=page,
        source_page_index=page - 1,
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

class TestContinuationPrefixes(unittest.TestCase):

    def test_lowercase_continuation(self):
        self.assertTrue(
            starts_with_continuation(
                "hydroxyapatite nanoparticles improve the material."
            )
        )

    def test_citation_prefixed_continuation(self):
        self.assertTrue(
            starts_with_continuation(
                "[7], silica nanoparticles were incorporated."
            )
        )

    def test_numeric_continuation(self):
        self.assertTrue(
            starts_with_continuation(
                "0 wt % to 1 wt % increased conductivity."
            )
        )

    def test_uppercase_sentence_is_not_continuation(self):
        self.assertFalse(
            starts_with_continuation(
                "The material properties improved."
            )
        )

    def test_empty_text_is_not_continuation(self):
        self.assertFalse(starts_with_continuation(""))

    def test_unrecognized_symbol_is_not_continuation(self):
        self.assertFalse(
            starts_with_continuation(
                "@unexpected beginning"
            )
        )

class TestCrossPageReconstruction(unittest.TestCase):

    def setUp(self):
        self.first = make_text(
            "text_page_1",
            "The highest elongation was achieved by",
            page=1,
            bbox=(0.10, 0.80, 0.49, 0.94),
        )

        self.second = make_text(
            "text_page_2",
            "hydroxyapatite nanoparticles improved elongation.",
            page=2,
            bbox=(0.10, 0.05, 0.49, 0.20),
            block_index=1,
        )

    def test_lowercase_continuation_across_pages(self):
        allowed, evidence = can_reconstruct_across_pages(
            self.first,
            self.second,
        )
        self.assertTrue(allowed)
        self.assertIn("incomplete_ending", evidence)

    def test_numeric_continuation_across_pages(self):
        self.first.searchable_text = (
            "The conductivity increased when the concentration increased from"
        )
        self.second.searchable_text = (
            "0 wt % to 1 wt %, the conductivity increased."
        )

        allowed, evidence = can_reconstruct_across_pages(
            self.first,
            self.second,
        )

        self.assertTrue(allowed)
        self.assertIn("numeric_continuation", evidence)

    def test_table_only_intervening_page_is_allowed(self):
        self.second.page_number = 3
        self.second.source_page_index = 2

        table = make_visual(
            "table_page_2",
            ElementType.TABLE,
            page=2,
        )

        allowed, _ = can_reconstruct_across_pages(
            self.first,
            self.second,
            intervening_elements=[table],
        )

        self.assertTrue(allowed)

    def test_completed_sentence_is_not_merged(self):
        self.first.searchable_text = (
            "The highest elongation was achieved by the material."
        )

        allowed, _ = can_reconstruct_across_pages(
            self.first,
            self.second,
        )

        self.assertFalse(allowed)

    def test_different_sections_are_not_merged(self):
        self.second.section_id = "another_section"

        allowed, _ = can_reconstruct_across_pages(
            self.first,
            self.second,
        )

        self.assertFalse(allowed)

    def test_bbox_position_alone_does_not_reject_continuation(self):
        self.second.bbox = (0.10, 0.55, 0.49, 0.75)

        allowed, evidence = can_reconstruct_across_pages(
            self.first,
            self.second,
        )

        self.assertTrue(allowed)
        self.assertIn("cross_page_transition", evidence)

    def test_intervening_prose_is_rejected(self):
        self.second.page_number = 3
        self.second.source_page_index = 2

        intervening_text = make_text(
            "intervening_text",
            "This is another paragraph on the intervening page.",
            page=2,
        )

        allowed, _ = can_reconstruct_across_pages(
            self.first,
            self.second,
            intervening_elements=[intervening_text],
        )

        self.assertFalse(allowed)

if __name__ == "__main__":
    unittest.main()
