"""Chunking arithmetic and text extraction."""

import pytest

from app.services.ingestion import chunk_text, extract_pdf


def words(n: int) -> str:
    return " ".join(str(i) for i in range(n))


class TestChunkText:
    def test_short_text_is_one_chunk(self):
        assert chunk_text("a b c", size=600, overlap=100) == ["a b c"]

    def test_empty_text_yields_no_chunks(self):
        assert chunk_text("", size=600, overlap=100) == []
        assert chunk_text("   ", size=600, overlap=100) == []

    def test_long_text_splits_with_overlap(self):
        chunks = chunk_text(words(1000), size=600, overlap=100)
        assert len(chunks) == 2
        assert len(chunks[0].split()) == 600

    def test_chunks_actually_overlap(self):
        """The tail of one chunk must reappear at the head of the next,
        otherwise a fact spanning the boundary is retrievable from neither."""
        chunks = chunk_text(words(1000), size=600, overlap=100)
        first, second = chunks[0].split(), chunks[1].split()
        assert first[-100:] == second[:100]

    def test_every_word_survives_chunking(self):
        """No word may be dropped, or the chunk covers material it cannot cite."""
        chunks = chunk_text(words(1000), size=600, overlap=100)
        seen = {w for chunk in chunks for w in chunk.split()}
        assert seen == {str(i) for i in range(1000)}

    def test_no_infinite_loop_when_overlap_exceeds_size(self):
        """step = max(size - overlap, 1) guards this; if the guard is removed
        range() gets a zero or negative step and the call blows up."""
        chunks = chunk_text(words(50), size=10, overlap=20)
        assert len(chunks) > 0
        assert len(chunks) < 100  # terminated rather than looping

    def test_exact_multiple_does_not_emit_trailing_empty_chunk(self):
        chunks = chunk_text(words(600), size=600, overlap=100)
        assert chunks == [words(600)]

    @pytest.mark.parametrize("size,overlap", [(600, 100), (100, 20), (50, 0), (10, 9)])
    def test_chunks_never_exceed_size(self, size, overlap):
        for chunk in chunk_text(words(500), size=size, overlap=overlap):
            assert len(chunk.split()) <= size


class TestExtractPdf:
    def test_extracts_page_and_location(self, sample_pdf):
        pages = extract_pdf(str(sample_pdf))
        assert len(pages) == 1
        location, text = pages[0]
        assert location == "page 1"
        assert "powerhouse" in text

    def test_pages_without_text_are_skipped(self, tmp_path):
        """A blank page must not produce an empty chunk that pollutes the index."""
        import fitz

        path = tmp_path / "blank.pdf"
        doc = fitz.open()
        doc.new_page()  # blank
        page = doc.new_page()
        page.insert_text((72, 72), "Only the second page has text.")
        doc.save(path)
        doc.close()

        pages = extract_pdf(str(path))
        assert len(pages) == 1
        assert pages[0][0] == "page 2"  # numbering still reflects the real page
