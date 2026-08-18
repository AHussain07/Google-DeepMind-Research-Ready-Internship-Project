"""The statistical plan, fixed before collection.

The design is paired: every mode answers the same questions, so the unit of
analysis is the question and each question contributes one value per mode. That
pairing is the whole reason a study this small can say anything at all, because
it removes between-question variance (some concepts are simply harder) from the
comparison.

What is pre-specified here:

  * **Primary test.** Friedman across the three modes on probe delta, then
    Wilcoxon signed-rank for the three pairwise comparisons, with Holm
    correction. Non-parametric because coverage fractions on twenty questions
    are not normal and there is no reason to pretend otherwise.
  * **Effect size with a bootstrap confidence interval on every comparison.**
    No comparison is reported as a p value alone: with n this small, a p value
    says almost nothing and an interval says how little.
  * **Minimum detectable effect, computed by simulation and published whatever
    the result.** Twenty paired triples detect only a large effect. Saying so
    up front is the difference between a negative result and a null one.

Everything not named here is exploratory and is labelled as such in the output.
"""

from __future__ import annotations

import math
import random
from itertools import combinations

BOOTSTRAP_SAMPLES = 10_000
ALPHA = 0.05


# --- Primitives ---------------------------------------------------------------


def mean(xs) -> float:
    xs = list(xs)
    return sum(xs) / len(xs) if xs else 0.0


def _rank(values: list[float]) -> list[float]:
    """Ranks with ties averaged, which is what both tests below assume."""
    order = sorted(range(len(values)), key=lambda i: values[i])
    ranks = [0.0] * len(values)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and values[order[j + 1]] == values[order[i]]:
            j += 1
        avg = (i + j) / 2 + 1
        for k in range(i, j + 1):
            ranks[order[k]] = avg
        i = j + 1
    return ranks


def _normal_sf(z: float) -> float:
    """Upper tail of the standard normal, via erfc."""
    return 0.5 * math.erfc(z / math.sqrt(2))


def _chi2_sf(x: float, df: int) -> float:
    """Upper tail of chi-squared. Exact for even df, series for odd.

    Written out rather than pulled from scipy so the suite has one fewer heavy
    dependency for two distributions it uses twice.
    """
    if x <= 0:
        return 1.0
    if df == 1:
        return 2 * _normal_sf(math.sqrt(x))
    if df == 2:
        return math.exp(-x / 2)
    # Recurrence: chi2_sf(x, df) = chi2_sf(x, df-2) + term
    if df % 2 == 0:
        total, term = math.exp(-x / 2), math.exp(-x / 2)
        for k in range(1, df // 2):
            term *= x / (2 * k)
            total += term
        return min(1.0, total)
    total = 2 * _normal_sf(math.sqrt(x))
    term = math.sqrt(2 * x / math.pi) * math.exp(-x / 2)
    total += term
    for k in range(1, (df - 1) // 2):
        term *= x / (2 * k + 1)
        total += term
    return min(1.0, total)


# --- Tests --------------------------------------------------------------------


def friedman(blocks: list[list[float]]) -> dict:
    """Friedman test across k related samples. `blocks` is one row per question.

    Answers: is there any difference between the three modes at all? Running the
    pairwise tests without it inflates the false positive rate.
    """
    blocks = [b for b in blocks if len(set(b)) >= 1]
    n, k = len(blocks), len(blocks[0]) if blocks else 0
    if n < 2 or k < 2:
        return {"n": n, "k": k, "statistic": None, "p": None,
                "note": "too few blocks for a Friedman test"}

    rank_sums = [0.0] * k
    for block in blocks:
        for j, r in enumerate(_rank(list(block))):
            rank_sums[j] += r

    stat = (12.0 / (n * k * (k + 1))) * sum(r * r for r in rank_sums) - 3 * n * (k + 1)
    # Tie correction is omitted deliberately: with coverage fractions ties are
    # common, and the uncorrected statistic is conservative, which is the
    # direction to err in on a sample this size.
    return {
        "n": n, "k": k,
        "statistic": round(stat, 4),
        "df": k - 1,
        "p": round(_chi2_sf(stat, k - 1), 5),
        "mean_ranks": [round(r / n, 3) for r in rank_sums],
    }


def wilcoxon(a: list[float], b: list[float]) -> dict:
    """Wilcoxon signed-rank on paired samples, normal approximation.

    Zero differences are dropped (Wilcoxon's own convention). With a small n and
    many ties the approximation is rough, which is why the effect size and its
    interval carry the interpretation rather than the p value.
    """
    diffs = [x - y for x, y in zip(a, b, strict=True) if x != y]
    n = len(diffs)
    if n < 6:
        return {"n_nonzero": n, "statistic": None, "p": None,
                "note": "too few non-zero differences for a meaningful test"}

    ranks = _rank([abs(d) for d in diffs])
    w_plus = sum(r for d, r in zip(diffs, ranks, strict=True) if d > 0)
    w_minus = sum(r for d, r in zip(diffs, ranks, strict=True) if d < 0)
    w = min(w_plus, w_minus)
    mu = n * (n + 1) / 4
    sigma = math.sqrt(n * (n + 1) * (2 * n + 1) / 24)
    z = (w - mu + 0.5) / sigma if sigma else 0.0
    return {
        "n_nonzero": n,
        "statistic": round(w, 2),
        "z": round(z, 4),
        "p": round(min(1.0, 2 * _normal_sf(abs(z))), 5),
    }


def holm(pvalues: dict[str, float]) -> dict[str, float]:
    """Holm-Bonferroni correction across a family of comparisons."""
    usable = {k: v for k, v in pvalues.items() if v is not None}
    ordered = sorted(usable.items(), key=lambda kv: kv[1])
    m = len(ordered)
    adjusted, running = {}, 0.0
    for i, (key, p) in enumerate(ordered):
        running = max(running, min(1.0, (m - i) * p))
        adjusted[key] = round(running, 5)
    for key in pvalues:
        adjusted.setdefault(key, None)
    return adjusted


# --- Effect size --------------------------------------------------------------


def paired_effect(a: list[float], b: list[float], seed: int = 20260724) -> dict:
    """Mean paired difference with a bootstrap CI, plus a rank-based effect size.

    The rank-biserial correlation is reported alongside the mean because the
    mean of twenty coverage differences is easily dragged by one question, and
    the rank version says whether the direction is consistent.
    """
    diffs = [x - y for x, y in zip(a, b, strict=True)]
    n = len(diffs)
    if n < 3:
        return {"n": n, "mean_difference": None, "note": "too few pairs"}

    rng = random.Random(seed)
    boots = []
    for _ in range(BOOTSTRAP_SAMPLES):
        sample = [diffs[rng.randrange(n)] for _ in range(n)]
        boots.append(sum(sample) / n)
    boots.sort()
    lo = boots[int(0.025 * BOOTSTRAP_SAMPLES)]
    hi = boots[int(0.975 * BOOTSTRAP_SAMPLES) - 1]

    nonzero = [d for d in diffs if d != 0]
    if nonzero:
        ranks = _rank([abs(d) for d in nonzero])
        total = sum(ranks)
        favour = sum(r for d, r in zip(nonzero, ranks, strict=True) if d > 0)
        rbc = round(2 * favour / total - 1, 4) if total else 0.0
    else:
        rbc = 0.0

    return {
        "n": n,
        "mean_difference": round(mean(diffs), 4),
        "ci95": [round(lo, 4), round(hi, 4)],
        "crosses_zero": lo <= 0 <= hi,
        "rank_biserial": rbc,
        "wins": sum(1 for d in diffs if d > 0),
        "losses": sum(1 for d in diffs if d < 0),
        "ties": sum(1 for d in diffs if d == 0),
    }


# --- Power --------------------------------------------------------------------


def minimum_detectable_effect(
    n_questions: int,
    observed_sd: float,
    seed: int = 20260724,
    power: float = 0.80,
) -> dict:
    """Smallest paired difference this design could detect, by simulation.

    Simulates paired differences drawn from a normal with the observed spread,
    runs the same Wilcoxon the study uses, and finds the smallest true effect
    detected at the target power. Published whatever the result, so a null is
    read as "too small to see an effect of this size" rather than "no effect".
    """
    if n_questions < 6 or observed_sd <= 0:
        return {"n": n_questions, "mde": None, "note": "insufficient data to simulate"}

    rng = random.Random(seed)
    trials = 400
    for step in range(1, 41):
        effect = step * 0.025 * max(observed_sd, 0.01) * 4
        detected = 0
        for _ in range(trials):
            diffs = [rng.gauss(effect, observed_sd) for _ in range(n_questions)]
            result = wilcoxon(diffs, [0.0] * n_questions)
            if result.get("p") is not None and result["p"] < ALPHA:
                detected += 1
        if detected / trials >= power:
            return {
                "n": n_questions,
                "observed_sd": round(observed_sd, 4),
                "mde": round(effect, 4),
                "power": power,
                "note": (f"With {n_questions} paired questions, a true difference smaller "
                         f"than {effect:.3f} coverage points would usually go undetected."),
            }
    return {"n": n_questions, "observed_sd": round(observed_sd, 4), "mde": None,
            "note": "no effect up to 4 SD reached the target power at this n"}


def sd(xs: list[float]) -> float:
    xs = list(xs)
    if len(xs) < 2:
        return 0.0
    m = mean(xs)
    return math.sqrt(sum((x - m) ** 2 for x in xs) / (len(xs) - 1))


# --- The whole primary analysis in one call -----------------------------------


def primary_analysis(by_mode: dict[str, list[float]], modes: list[str]) -> dict:
    """Friedman, then Holm-corrected pairwise Wilcoxon, with effect sizes.

    `by_mode` must be aligned: index i is the same question in every mode.
    """
    lengths = {m: len(by_mode.get(m, [])) for m in modes}
    if len(set(lengths.values())) != 1 or not all(lengths.values()):
        return {"error": "modes are not aligned on the same questions", "lengths": lengths}

    blocks = [[by_mode[m][i] for m in modes] for i in range(lengths[modes[0]])]
    omnibus = friedman(blocks)

    pairwise, raw_p = {}, {}
    for x, y in combinations(modes, 2):
        key = f"{x}_vs_{y}"
        test = wilcoxon(by_mode[x], by_mode[y])
        pairwise[key] = {"test": test, "effect": paired_effect(by_mode[x], by_mode[y])}
        raw_p[key] = test.get("p")

    for key, adj in holm(raw_p).items():
        pairwise[key]["p_holm"] = adj

    all_diffs = [d for x, y in combinations(modes, 2)
                 for d in (a - b for a, b in zip(by_mode[x], by_mode[y], strict=True))]
    return {
        "per_mode_mean": {m: round(mean(by_mode[m]), 4) for m in modes},
        "per_mode_sd": {m: round(sd(by_mode[m]), 4) for m in modes},
        "omnibus_friedman": omnibus,
        "pairwise": pairwise,
        "minimum_detectable_effect": minimum_detectable_effect(
            lengths[modes[0]], sd(all_diffs)
        ),
        "alpha": ALPHA,
        "note": "Paired by question. Effect sizes and intervals carry the interpretation, not the p values.",
    }
