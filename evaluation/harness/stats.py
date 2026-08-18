"""Small statistics helpers, shared so every number in the report is computed
the same way. Deliberately dependency-light (stdlib + numpy)."""

from __future__ import annotations

import math
from collections.abc import Sequence


def mean(xs: Sequence[float]) -> float:
    return sum(xs) / len(xs) if xs else 0.0


def std(xs: Sequence[float], ddof: int = 1) -> float:
    """Sample standard deviation (ddof=1). 0.0 for fewer than two points."""
    n = len(xs)
    if n < 2:
        return 0.0
    m = mean(xs)
    return math.sqrt(sum((x - m) ** 2 for x in xs) / (n - ddof))


def mean_std(xs: Sequence[float]) -> dict:
    return {"mean": round(mean(xs), 4), "std": round(std(xs), 4), "n": len(xs)}


def pct(count: int, total: int) -> dict:
    """A percentage that always carries its raw counts, per the ground rules."""
    p = (100.0 * count / total) if total else 0.0
    return {"pct": round(p, 1), "count": count, "total": total, "label": f"{p:.1f}% ({count}/{total})"}


def percentiles(xs: Sequence[float], ps=(50, 90, 95, 99)) -> dict:
    if not xs:
        return {f"p{p}": None for p in ps}
    import numpy as np

    arr = np.asarray(sorted(xs), dtype=float)
    return {f"p{p}": round(float(np.percentile(arr, p, method="linear")), 4) for p in ps}


def cohens_d(a: Sequence[float], b: Sequence[float]) -> float | None:
    """Effect size for the difference in means, pooled SD. None when undefined."""
    if len(a) < 2 or len(b) < 2:
        return None
    na, nb = len(a), len(b)
    va, vb = std(a) ** 2, std(b) ** 2
    pooled = math.sqrt(((na - 1) * va + (nb - 1) * vb) / (na + nb - 2))
    if pooled == 0:
        return None
    return round((mean(a) - mean(b)) / pooled, 4)


def underpowered(n: int, threshold: int = 30) -> bool:
    return n < threshold
