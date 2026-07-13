"""Faithfulness verdict parsing and retrieval strength.

_parse_verdict has to survive whatever the model returns, including prose
around the JSON and malformed counts. If it silently returns a wrong number the
confidence badge lies to the student, so the edge cases are covered closely.
"""

from app.services.confidence import _parse_verdict, retrieval_strength


class TestRetrievalStrength:
    def test_mean_of_scores(self):
        chunks = [{"score": 0.8}, {"score": 0.6}]
        assert retrieval_strength(chunks) == 0.7

    def test_no_chunks_is_none(self):
        assert retrieval_strength([]) is None

    def test_scores_are_clipped_to_the_unit_range(self):
        """Floating point can nudge a cosine just past 1.0, and a negative
        similarity should not drag the mean below 0."""
        assert retrieval_strength([{"score": 1.02}]) == 1.0
        assert retrieval_strength([{"score": -0.5}]) == 0.0


class TestParseVerdict:
    def test_plain_json(self):
        assert _parse_verdict('{"supported_claims": 3, "total_claims": 4}') == (3, 4)

    def test_json_wrapped_in_prose(self):
        raw = 'Here is my analysis:\n{"supported_claims": 1, "total_claims": 2}\nDone.'
        assert _parse_verdict(raw) == (1, 2)

    def test_json_in_a_code_fence(self):
        raw = '```json\n{"supported_claims": 2, "total_claims": 2}\n```'
        assert _parse_verdict(raw) == (2, 2)

    def test_claims_list_is_preferred_over_stated_totals(self):
        """The model's own arithmetic is not trusted: recounting the per-claim
        verdicts is the whole point of asking for them."""
        raw = """{
            "claims": [
                {"claim": "a", "supported": true},
                {"claim": "b", "supported": false},
                {"claim": "c", "supported": true}
            ],
            "supported_claims": 99,
            "total_claims": 99
        }"""
        assert _parse_verdict(raw) == (2, 3)

    def test_supported_is_capped_at_total(self):
        """More supported claims than total claims is nonsense and would push
        confidence above 100%."""
        assert _parse_verdict('{"supported_claims": 7, "total_claims": 3}') == (3, 3)

    def test_zero_claims_is_reported_faithfully(self):
        assert _parse_verdict('{"supported_claims": 0, "total_claims": 0}') == (0, 0)

    def test_negative_counts_are_rejected(self):
        assert _parse_verdict('{"supported_claims": -1, "total_claims": 3}') is None

    def test_unparseable_input_is_none(self):
        assert _parse_verdict("I could not determine this.") is None
        assert _parse_verdict("") is None
        assert _parse_verdict("{not valid json}") is None

    def test_missing_keys_are_none(self):
        assert _parse_verdict('{"something_else": 1}') is None

    def test_non_numeric_counts_are_none(self):
        assert _parse_verdict('{"supported_claims": "three", "total_claims": "four"}') is None

    def test_empty_claims_list_falls_through_to_totals(self):
        assert _parse_verdict('{"claims": [], "supported_claims": 1, "total_claims": 2}') == (1, 2)
