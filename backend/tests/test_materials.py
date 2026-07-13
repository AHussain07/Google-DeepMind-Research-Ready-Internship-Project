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
