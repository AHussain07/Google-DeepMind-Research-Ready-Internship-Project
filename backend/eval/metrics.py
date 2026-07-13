"""Evaluation metrics.

Kept as pure functions with no I/O so they can be unit tested, and so the
numbers reported in the write-up are reproducible from the definitions here
rather than from whatever run.py happened to do.
"""

from dataclasses import dataclass


def hit(retrieved: list[str], expected: list[str]) -> bool:
    """True when any retrieved location is one the answer could be grounded in.

    Locations are compared, not chunk ids, because a question is answerable
    from a slide regardless of how that slide happened to be chunked.
    """
    return bool(set(retrieved) & set(expected))


def reciprocal_rank(retrieved: list[str], expected: list[str]) -> float:
    """1/rank of the first relevant location, 0 when none was retrieved.

    Averaged over the question set this is MRR: it rewards putting the right
    slide first rather than merely somewhere in the top k, which matters here
    because the answer is generated from the retrieved chunks in order.
    """
    wanted = set(expected)
    for rank, location in enumerate(retrieved, start=1):
        if location in wanted:
            return 1.0 / rank
    return 0.0


def recall_at_k(retrieved: list[str], expected: list[str], k: int) -> float:
    """Share of the expected locations found in the top k."""
    if not expected:
        return 0.0
    found = set(retrieved[:k]) & set(expected)
    return len(found) / len(expected)


def mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


@dataclass
class RefusalScores:
    """How well the similarity threshold separates answerable questions from
    out-of-scope ones.

    "Positive" is a refusal. Recall is the share of out-of-scope questions the
    tutor correctly refused; precision is the share of its refusals that were
    warranted. Both matter and they trade off: a high threshold refuses
    everything (perfect recall, poor precision) and a low one answers
    everything (the opposite). The sweep exists to find the balance.
    """

    true_positives: int  # out of scope, correctly refused
    false_positives: int  # answerable, wrongly refused
    true_negatives: int  # answerable, correctly answered
    false_negatives: int  # out of scope, wrongly answered

    @property
    def precision(self) -> float:
        denominator = self.true_positives + self.false_positives
        return self.true_positives / denominator if denominator else 0.0

    @property
    def recall(self) -> float:
        denominator = self.true_positives + self.false_negatives
        return self.true_positives / denominator if denominator else 0.0

    @property
    def f1(self) -> float:
        if self.precision + self.recall == 0:
            return 0.0
        return 2 * self.precision * self.recall / (self.precision + self.recall)

    @property
    def accuracy(self) -> float:
        total = (
            self.true_positives
            + self.false_positives
            + self.true_negatives
            + self.false_negatives
        )
        correct = self.true_positives + self.true_negatives
        return correct / total if total else 0.0


def score_refusals(
    predictions: list[tuple[bool, bool]],
) -> RefusalScores:
    """Score (refused, should_refuse) pairs."""
    scores = RefusalScores(0, 0, 0, 0)
    for refused, should_refuse in predictions:
        if should_refuse and refused:
            scores.true_positives += 1
        elif should_refuse and not refused:
            scores.false_negatives += 1
        elif not should_refuse and refused:
            scores.false_positives += 1
        else:
            scores.true_negatives += 1
    return scores
