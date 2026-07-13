"""Evaluation metrics.

The numbers these produce end up in the report, so they are worth pinning down:
a silently wrong MRR would misrepresent the system rather than just break it.
"""

from eval.metrics import hit, mean, recall_at_k, reciprocal_rank, score_refusals


class TestHit:
    def test_hit_when_a_relevant_location_is_retrieved(self):
        assert hit(["slide 3", "slide 9"], ["slide 9"])

    def test_miss_when_none_is_relevant(self):
        assert not hit(["slide 3", "slide 4"], ["slide 9"])

    def test_no_retrieval_is_a_miss(self):
        assert not hit([], ["slide 9"])

    def test_any_one_of_several_expected_locations_counts(self):
        assert hit(["slide 40"], ["slide 39", "slide 40", "slide 41"])


class TestReciprocalRank:
    def test_first_position_scores_one(self):
        assert reciprocal_rank(["slide 9", "slide 3"], ["slide 9"]) == 1.0

    def test_second_position_scores_a_half(self):
        assert reciprocal_rank(["slide 3", "slide 9"], ["slide 9"]) == 0.5

    def test_third_position_scores_a_third(self):
        assert reciprocal_rank(["a", "b", "slide 9"], ["slide 9"]) == 1 / 3

    def test_not_retrieved_scores_zero(self):
        assert reciprocal_rank(["a", "b"], ["slide 9"]) == 0.0

    def test_only_the_first_relevant_hit_counts(self):
        """MRR is about the rank of the first relevant result, so a second
        relevant result further down must not improve the score."""
        assert reciprocal_rank(["x", "slide 9", "slide 10"], ["slide 9", "slide 10"]) == 0.5


class TestRecallAtK:
    def test_all_expected_found(self):
        assert recall_at_k(["slide 1", "slide 2"], ["slide 1", "slide 2"], k=5) == 1.0

    def test_half_found(self):
        assert recall_at_k(["slide 1", "slide 3"], ["slide 1", "slide 2"], k=5) == 0.5

    def test_k_truncates_the_retrieved_list(self):
        """A relevant result below the cut-off must not count."""
        assert recall_at_k(["slide 3", "slide 1"], ["slide 1"], k=1) == 0.0
        assert recall_at_k(["slide 3", "slide 1"], ["slide 1"], k=2) == 1.0

    def test_no_expected_locations_is_zero(self):
        assert recall_at_k(["slide 1"], [], k=5) == 0.0


class TestMean:
    def test_mean_of_values(self):
        assert mean([1.0, 0.0, 0.5]) == 0.5

    def test_mean_of_nothing_is_zero_not_an_error(self):
        assert mean([]) == 0.0


class TestScoreRefusals:
    def test_perfect_separation(self):
        # (refused, should_refuse)
        scores = score_refusals([(False, False), (False, False), (True, True), (True, True)])
        assert scores.precision == 1.0
        assert scores.recall == 1.0
        assert scores.f1 == 1.0
        assert scores.accuracy == 1.0

    def test_refusing_nothing(self):
        """The failure mode the sweep caught: a threshold so low that no
        out-of-scope question is ever refused."""
        scores = score_refusals([(False, False), (False, True), (False, True)])
        assert scores.recall == 0.0
        assert scores.precision == 0.0  # no refusals at all
        assert scores.f1 == 0.0
        assert scores.accuracy == 1 / 3

    def test_refusing_everything(self):
        scores = score_refusals([(True, False), (True, False), (True, True)])
        assert scores.recall == 1.0  # caught the one it should have
        assert scores.precision == 1 / 3  # but refused two it should not have
        assert scores.accuracy == 1 / 3

    def test_counts_land_in_the_right_buckets(self):
        scores = score_refusals([(True, True), (True, False), (False, False), (False, True)])
        assert scores.true_positives == 1
        assert scores.false_positives == 1
        assert scores.true_negatives == 1
        assert scores.false_negatives == 1
        assert scores.accuracy == 0.5

    def test_empty_input_does_not_divide_by_zero(self):
        scores = score_refusals([])
        assert scores.precision == 0.0
        assert scores.recall == 0.0
        assert scores.f1 == 0.0
        assert scores.accuracy == 0.0
