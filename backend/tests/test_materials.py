"""Flashcard parsing for the Anki export, and generation retention.

The regex has to hold multi-line answers together and stop cleanly at the next
question, or cards get truncated or merged in the student's deck.
"""

from app.services import materials
from app.services.materials import MAX_RETAINED_GENERATIONS, get_generation, parse_flashcards


class TestGenerationRetention:
    """Generated materials are held in memory, so the store must be bounded or
    it grows without limit for the life of the process."""

    def _store(self, generation_id: str) -> None:
        materials._generations[generation_id] = {"generation_id": generation_id}
        while len(materials._generations) > MAX_RETAINED_GENERATIONS:
            materials._generations.popitem(last=False)

    def test_oldest_generation_is_evicted_past_the_cap(self):
        for i in range(MAX_RETAINED_GENERATIONS + 10):
            self._store(f"gen-{i}")

        assert len(materials._generations) == MAX_RETAINED_GENERATIONS
        assert get_generation("gen-0") is None  # evicted
        assert get_generation(f"gen-{MAX_RETAINED_GENERATIONS + 9}") is not None  # newest kept

    def test_downloading_a_generation_keeps_it_alive(self):
        """A material being actively downloaded should not be evicted from
        under the user by newer generations."""
        self._store("keep-me")
        for i in range(MAX_RETAINED_GENERATIONS - 1):
            self._store(f"filler-{i}")

        get_generation("keep-me")  # refreshes its position

        self._store("newest")  # forces one eviction
        assert get_generation("keep-me") is not None
        assert get_generation("filler-0") is None  # the true oldest went instead


class TestNormaliseGenerated:
    """Two repairs applied to every generated material.

    Both exist because the model gets these wrong often enough to reach a
    student: a looping character run that swallows the rest of the document,
    and a Mermaid node written as a bare quoted string, which leaves the
    diagram unrenderable.
    """

    def test_a_degenerate_run_is_collapsed(self):
        content = f"# Guide\n\n{'-' * 500}\n\nKey definitions"
        out = materials._normalise_generated(content)
        assert "-" * 500 not in out
        assert "Key definitions" in out  # the content after it survives

    def test_a_short_rule_is_left_alone(self):
        """The FAQ prompt asks for a 28-character rule; it must not be touched."""
        content = "─" * 28
        assert materials._normalise_generated(content) == content

    def test_a_bare_quoted_node_gets_an_id(self):
        content = '```mermaid\ngraph TD\nA[Plagiarism] -->|is| "Using another person\'s ideas"\n```'
        out = materials._normalise_generated(content)
        assert '-->|is| N1["Using another person\'s ideas"]' in out

    def test_the_same_text_keeps_one_id_so_the_graph_stays_connected(self):
        content = (
            "```mermaid\ngraph TD\n"
            'A[X] --> "Shared node"\n'
            '"Shared node" --> B[Y]\n'
            "```"
        )
        out = materials._normalise_generated(content)
        assert out.count('N1["Shared node"]') == 2
        assert "N2" not in out

    def test_properly_written_nodes_are_untouched(self):
        content = '```mermaid\ngraph TD\nA[Plagiarism] -->|is| B["Another person\'s ideas"]\n```'
        assert materials._normalise_generated(content) == content

    def test_quoted_text_outside_a_diagram_is_untouched(self):
        """Prose is full of quotations; only Mermaid blocks are rewritten."""
        content = 'The lecture defines it as "using another person\'s ideas".'
        assert materials._normalise_generated(content) == content

    def test_each_diagram_numbers_its_own_nodes(self):
        content = (
            '```mermaid\ngraph TD\nA[P] --> "first"\n```\n\n'
            '```mermaid\ngraph TD\nB[Q] --> "second"\n```'
        )
        out = materials._normalise_generated(content)
        assert 'N1["first"]' in out
        assert 'N1["second"]' in out  # numbering restarts per diagram


class TestParseFlashcards:
    def test_parses_a_simple_pair(self):
        md = "**Q1:** What is ATP?\n**A1:** The energy currency of the cell."
        assert parse_flashcards(md) == [
            ("What is ATP?", "The energy currency of the cell.")
        ]

    def test_parses_several_cards(self):
        md = (
            "**Q1:** First?\n**A1:** One.\n\n"
            "**Q2:** Second?\n**A2:** Two.\n\n"
            "**Q3:** Third?\n**A3:** Three."
        )
        cards = parse_flashcards(md)
        assert len(cards) == 3
        assert cards[2] == ("Third?", "Three.")

    def test_multi_line_answer_is_kept_whole(self):
        md = "**Q1:** List the phases.\n**A1:** - G1\n- S\n- G2\n- M\n\n**Q2:** Next?\n**A2:** Done."
        cards = parse_flashcards(md)
        assert len(cards) == 2
        assert "- G1" in cards[0][1]
        assert "- M" in cards[0][1]
        # The next question must not bleed into the previous answer.
        assert "Next?" not in cards[0][1]

    def test_surrounding_prose_is_ignored(self):
        md = "# Flashcards\n\nHere are your cards.\n\n**Q1:** A?\n**A1:** B."
        assert parse_flashcards(md) == [("A?", "B.")]

    def test_no_cards_yields_empty_list(self):
        assert parse_flashcards("Just a summary, no cards here.") == []
        assert parse_flashcards("") == []

    def test_double_digit_numbering(self):
        md = "**Q10:** Tenth?\n**A10:** Yes."
        assert parse_flashcards(md) == [("Tenth?", "Yes.")]


class TestFiguresReachStudyMaterial:
    """Generated material is built from the indexed chunks, so a figure
    description reaches a summary or a concept map by the same route as the
    slide's own text. Worth pinning down: it is the difference between the
    diagrams being searchable and the diagrams being teachable.
    """

    def _indexed(self, text: str) -> str:
        import numpy as np

        from app.services.store import EMBEDDING_DIM, get_record_store, get_vector_store

        records = get_record_store()
        doc = records.create_document("Hadoop.pdf", "pdf", "/tmp/Hadoop.pdf")
        records.set_document_status(doc["id"], "ready")
        get_vector_store().add(
            np.zeros((1, EMBEDDING_DIM), dtype="float32"),
            [{
                "document_id": doc["id"],
                "filename": "Hadoop.pdf",
                "location": "page 13",
                "text": text,
            }],
        )
        return doc["id"]

    def test_a_figure_description_is_sent_to_the_generator(self, isolated_data_dir):
        figure = (
            "13\n\n[Figure] A data flow diagram illustrating MapReduce. "
            "The output box contains `are 2`, `Hello 2`, `Hi 1`."
        )
        doc_id = self._indexed(figure)
        material = materials._collect_material([doc_id])
        assert "[Figure]" in material
        assert "MapReduce" in material
        assert "`are 2`" in material
        assert "(page 13):" in material  # and it keeps the slide it came from

    def test_a_slide_that_is_only_a_figure_still_contributes(self, isolated_data_dir):
        """Before figure descriptions this slide had no text at all, so it was
        never indexed and could not appear in any generated material."""
        doc_id = self._indexed("[Figure] Architecture diagram: NameNode above three DataNodes.")
        assert "NameNode" in materials._collect_material([doc_id])
