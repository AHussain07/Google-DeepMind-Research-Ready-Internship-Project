"""Citation mapping, source grouping and location merging.

These are the functions that decide which sources the student is shown. A bug
here means the tutor cites the wrong page, which is worse than not citing at
all, so they are covered thoroughly.
"""

from app.services.generation import (
    build_context,
    extract_sources,
    group_chunks_by_document,
    is_refusal,
    merge_locations,
)


def chunk(doc_id, filename, location, text="text", score=0.9):
    return {
        "document_id": doc_id,
        "filename": filename,
        "location": location,
        "text": text,
        "score": score,
    }


class TestMergeLocations:
    def test_single_location_unchanged(self):
        assert merge_locations(["page 3"]) == "page 3"

    def test_same_kind_merges_and_pluralises(self):
        assert merge_locations(["page 3", "page 7"]) == "pages 3, 7"

    def test_numbers_are_sorted_not_left_in_retrieval_order(self):
        assert merge_locations(["page 7", "page 3", "page 12"]) == "pages 3, 7, 12"

    def test_duplicates_collapse(self):
        assert merge_locations(["page 3", "page 3"]) == "page 3"

    def test_mixed_kinds_fall_back_to_joining(self):
        assert merge_locations(["page 3", "slide 2"]) == "page 3; slide 2"

    def test_slides_pluralise_too(self):
        assert merge_locations(["slide 1", "slide 2"]) == "slides 1, 2"


class TestGroupChunksByDocument:
    def test_chunks_from_one_document_become_one_group(self):
        groups = group_chunks_by_document(
            [chunk("a", "A.pdf", "page 1"), chunk("a", "A.pdf", "page 2")]
        )
        assert len(groups) == 1
        assert len(groups[0]["chunks"]) == 2

    def test_retrieval_order_is_preserved(self):
        """Group order determines the [Sn] numbering, so it must follow
        retrieval rank rather than dict ordering."""
        groups = group_chunks_by_document(
            [chunk("b", "B.pdf", "page 1"), chunk("a", "A.pdf", "page 1")]
        )
        assert [g["document_id"] for g in groups] == ["b", "a"]

    def test_empty_input(self):
        assert group_chunks_by_document([]) == []


class TestBuildContext:
    def test_numbering_starts_at_one_and_labels_each_document(self):
        groups = group_chunks_by_document(
            [chunk("a", "A.pdf", "page 1"), chunk("b", "B.pdf", "slide 4")]
        )
        context = build_context(groups)
        assert "[S1] A.pdf" in context
        assert "[S2] B.pdf" in context


class TestExtractSources:
    def test_cited_source_is_returned(self):
        groups = group_chunks_by_document([chunk("a", "A.pdf", "page 1")])
        sources = extract_sources("The answer is 42 [S1].", groups)
        assert len(sources) == 1
        assert sources[0]["number"] == 1
        assert sources[0]["filename"] == "A.pdf"

    def test_uncited_documents_are_dropped(self):
        """Citing only S2 must not surface S1 as a source."""
        groups = group_chunks_by_document(
            [chunk("a", "A.pdf", "page 1"), chunk("b", "B.pdf", "page 1")]
        )
        sources = extract_sources("See [S2].", groups)
        assert [s["document_id"] for s in sources] == ["b"]

    def test_no_citations_falls_back_to_all_retrieved(self):
        groups = group_chunks_by_document(
            [chunk("a", "A.pdf", "page 1"), chunk("b", "B.pdf", "page 1")]
        )
        sources = extract_sources("An answer with no citation markers.", groups)
        assert len(sources) == 2

    def test_out_of_range_citation_is_ignored(self):
        """A hallucinated [S9] must not index past the end of the group list."""
        groups = group_chunks_by_document([chunk("a", "A.pdf", "page 1")])
        sources = extract_sources("Nonsense [S9].", groups)
        # [S9] is invalid, so nothing was validly cited: fall back to all.
        assert len(sources) == 1
        assert sources[0]["document_id"] == "a"

    def test_repeated_citation_yields_one_source(self):
        groups = group_chunks_by_document([chunk("a", "A.pdf", "page 1")])
        sources = extract_sources("[S1] says this, and [S1] also says that.", groups)
        assert len(sources) == 1

    def test_locations_are_merged_across_chunks(self):
        groups = group_chunks_by_document(
            [chunk("a", "A.pdf", "page 7"), chunk("a", "A.pdf", "page 3")]
        )
        sources = extract_sources("[S1]", groups)
        assert sources[0]["location"] == "pages 3, 7"


class TestIsRefusal:
    def test_detects_the_canonical_refusal(self):
        from app.services.generation import NOT_FOUND_ANSWER

        assert is_refusal(NOT_FOUND_ANSWER)

    def test_plain_answer_is_not_a_refusal(self):
        assert not is_refusal("Mitochondria produce ATP through respiration [S1].")

    def test_grounded_answer_mentioning_a_gap_is_not_a_refusal(self):
        """A cited answer that happens to note a gap in the sources must keep
        its sources and its faithfulness score."""
        answer = "The cell cycle has four phases [S1]. The sources do not contain the exact duration."
        assert not is_refusal(answer)
