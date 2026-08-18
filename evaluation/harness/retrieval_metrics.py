"""Retrieval metrics, location-based (a question is answerable from a page
however that page was chunked). Extends the definitions already used in
backend/eval/metrics.py with precision@k and per-k recall/hit."""

from __future__ import annotations


def _locset(expected) -> set:
    """Ground-truth locations as (document_id, location) pairs. Falls back to a
    bare location string when a document id was not recorded."""
    out = set()
    for e in expected:
        if isinstance(e, dict):
            out.add((e.get("document_id"), e["location"]))
        else:
            out.add((None, e))
    return out


def _retrieved_pairs(retrieved: list[dict], k: int) -> list[tuple]:
    return [(r.get("document_id"), r["location"]) for r in retrieved[:k]]


def _match(pair: tuple, wanted: set) -> bool:
    # Match on (doc, location); tolerate ground truth stored without a doc id.
    if pair in wanted:
        return True
    return any(w[0] is None and w[1] == pair[1] for w in wanted)


def hit_at_k(retrieved, expected, k) -> bool:
    wanted = _locset(expected)
    return any(_match(p, wanted) for p in _retrieved_pairs(retrieved, k))


def reciprocal_rank(retrieved, expected) -> float:
    wanted = _locset(expected)
    for rank, p in enumerate(_retrieved_pairs(retrieved, len(retrieved)), start=1):
        if _match(p, wanted):
            return 1.0 / rank
    return 0.0


def recall_at_k(retrieved, expected, k) -> float:
    """Share of the distinct expected locations found in the top k."""
    wanted = _locset(expected)
    if not wanted:
        return 0.0
    pairs = _retrieved_pairs(retrieved, k)
    found = 0
    for w in wanted:
        if w[0] is None:
            if any(p[1] == w[1] for p in pairs):
                found += 1
        elif w in pairs:
            found += 1
    return found / len(wanted)


def precision_at_k(retrieved, expected, k) -> float:
    """Share of the top-k retrieved chunks that are ground-truth locations."""
    wanted = _locset(expected)
    pairs = _retrieved_pairs(retrieved, k)
    if not pairs:
        return 0.0
    relevant = sum(1 for p in pairs if _match(p, wanted))
    return relevant / len(pairs)
