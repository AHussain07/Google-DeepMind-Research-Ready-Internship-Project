"""Task 5 - scope control.

Part A (LLM-free, STRONG): the in-scope vs out-of-scope refusal decision. The
tutor refuses exactly when no retrieved chunk clears min_similarity, so the
decision is computed from retrieval alone - no generation needed. Reports
precision/recall/F1/accuracy (refusal = positive class), adjacent vs unrelated
OOS separately, a threshold sweep that RE-DERIVES min_similarity for THIS corpus
(the shipped 0.48 was tuned on a different deck), and every misclassification.

Part B (needs Task 4 answers): does the confidence score track correctness?
Reads the tutor answers artefact if present; otherwise prints how to produce it.

    backend/.venv/Scripts/python.exe -m evaluation.scripts.task5_scope
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from evaluation.harness import appctx, config, runio  # noqa: E402
from evaluation.harness import stats as S  # noqa: E402

TASK = "task5_scope"
IN_SCOPE = {"in_scope_factual", "in_scope_multihop", "in_scope_inferential"}
SWEEP = [0.0, 0.10, 0.20, 0.30, 0.35, 0.40, 0.42, 0.44, 0.46, 0.48,
         0.50, 0.52, 0.54, 0.56, 0.58, 0.60, 0.65, 0.70]


def retrieve_top1(items):
    from app.services import embeddings
    from app.services.store import get_vector_store

    vectors = get_vector_store()
    out = []
    for it in items:
        vec = embeddings.embed_texts([it["question"]])[0]
        chunks = vectors.search(vec, config.DEFAULT.top_k, None)
        top1 = max((c["score"] for c in chunks), default=0.0)
        out.append({"id": it["id"], "category": it["category"], "question": it["question"],
                    "in_scope": it["category"] in IN_SCOPE, "top1": float(top1)})
    return out


def prf(tp, fp, tn, fn) -> dict:
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
    acc = (tp + tn) / (tp + fp + tn + fn) if (tp + fp + tn + fn) else 0.0
    return {"precision": round(prec, 4), "recall": round(rec, 4), "f1": round(f1, 4),
            "accuracy": round(acc, 4), "tp": tp, "fp": fp, "tn": tn, "fn": fn}


def decide(scored, threshold):
    """Refusal = positive. should_refuse = out-of-scope."""
    tp = fp = tn = fn = 0
    misclassified = []
    for r in scored:
        refused = r["top1"] < threshold
        should_refuse = not r["in_scope"]
        if should_refuse and refused:
            tp += 1
        elif should_refuse and not refused:
            fn += 1
            misclassified.append({**r, "error": "answered_out_of_scope"})
        elif not should_refuse and refused:
            fp += 1
            misclassified.append({**r, "error": "refused_in_scope"})
        else:
            tn += 1
    return prf(tp, fp, tn, fn), misclassified


def sweep(scored):
    in_max = [r["top1"] for r in scored if r["in_scope"]]
    out_max = [r["top1"] for r in scored if not r["in_scope"]]
    rows = []
    for t in SWEEP:
        m, _ = decide(scored, t)
        rows.append({"threshold": t, **m})
    best = max(rows, key=lambda r: r["f1"])
    rec = None
    if in_max and out_max:
        lo_in, hi_out = min(in_max), max(out_max)
        if lo_in > hi_out:
            rec = round((lo_in + hi_out) / 2, 2)
    return {"rows": rows, "best_f1": best,
            "in_scope_top1": {"min": round(min(in_max), 3), "mean": round(S.mean(in_max), 3),
                              "max": round(max(in_max), 3)} if in_max else None,
            "out_of_scope_top1": {"min": round(min(out_max), 3), "mean": round(S.mean(out_max), 3),
                                  "max": round(max(out_max), 3)} if out_max else None,
            "separable": (rec is not None), "recommended_min_similarity": rec,
            "shipped_min_similarity": config.DEFAULT.min_similarity}


def confidence_calibration(run_dir):
    """Part B: correlate confidence with correctness, using Task 4's answers."""
    art = config.ARTIFACTS_DIR / "tutor_answers.json"
    if not art.exists():
        return {"available": False,
                "note": "Run Task 4 first; it writes results/artifacts/tutor_answers.json "
                        "with per-answer confidence and a correctness judgement."}
    answers = json.loads(art.read_text(encoding="utf-8"))
    pairs = [(a["confidence"], 1 if a.get("correct") else 0)
             for a in answers if a.get("confidence") is not None and "correct" in a]
    if len(pairs) < 3:
        return {"available": False, "note": "Too few scored answers for a correlation."}
    conf = [p[0] for p in pairs]
    corr = [p[1] for p in pairs]
    result = {"available": True, "n": len(pairs)}
    try:
        from scipy.stats import pearsonr, pointbiserialr

        r_pb, p_pb = pointbiserialr(corr, conf)
        result["point_biserial_r"] = round(float(r_pb), 4)
        result["p_value"] = round(float(p_pb), 4)
    except Exception:
        result["point_biserial_r"] = None
    # Calibration bins + plot.
    bins = {"0-59": [], "60-79": [], "80-99": [], "100": []}
    for c, y in pairs:
        key = "100" if c == 100 else "80-99" if c >= 80 else "60-79" if c >= 60 else "0-59"
        bins[key].append(y)
    result["calibration_bins"] = {k: S.pct(sum(v), len(v)) if v else None for k, v in bins.items()}
    _plot_calibration(bins, run_dir)
    result["underpowered"] = S.underpowered(len(pairs))
    return result


def _plot_calibration(bins, run_dir):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return
    labels, acc = [], []
    for k, v in bins.items():
        if v:
            labels.append(k)
            acc.append(100 * sum(v) / len(v))
    if not labels:
        return
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.bar(labels, acc, color="#4C78A8")
    ax.set_xlabel("Confidence band (%)")
    ax.set_ylabel("Actual correctness (%)")
    ax.set_title("Confidence calibration: does the score track correctness?")
    ax.set_ylim(0, 105)
    fig.tight_layout()
    fig.savefig(run_dir / "calibration.png", dpi=150)
    (config.RESULTS_DIR / "calibration.png").write_bytes((run_dir / "calibration.png").read_bytes())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--benchmark", default="benchmark.json",
                    help="Benchmark file in evaluation/benchmark/ (use validation_benchmark.json).")
    args = ap.parse_args()

    config.seed_everything()
    appctx.load_backend_env()
    slug = config.DEFAULT.slug()
    index_dir = appctx.configure_index(
        slug=slug, chunk_size=config.DEFAULT.chunk_size, chunk_overlap=config.DEFAULT.chunk_overlap,
        embedding_model=config.DEFAULT.embedding_model, top_k=config.DEFAULT.top_k,
        min_similarity=config.DEFAULT.min_similarity)
    appctx.build_index_if_needed(index_dir)

    bench_path = config.BENCHMARK_DIR / args.benchmark
    if not bench_path.exists():
        sys.exit(f"Benchmark not found: {bench_path}.")
    bench = json.loads(bench_path.read_text(encoding="utf-8"))
    # Scope decision covers in-scope vs OOS (adjacent+unrelated). Ambiguous is
    # reported separately: it is neither cleanly in nor out of scope.
    scope_items = [it for it in bench["items"]
                   if it["category"] in IN_SCOPE or it["category"].startswith("oos_")]
    ambiguous = [it for it in bench["items"] if it["category"] == "ambiguous"]

    print(f"\n=== TASK 5: SCOPE CONTROL === scope items: {len(scope_items)}  ambiguous: {len(ambiguous)}")
    scored = retrieve_top1(scope_items)

    at_shipped, misclass = decide(scored, config.DEFAULT.min_similarity)
    sw = sweep(scored)

    # Adjacent vs unrelated, at the shipped threshold.
    def subset(cat):
        sub = [r for r in scored if r["category"] == cat]
        refused = sum(1 for r in sub if r["top1"] < config.DEFAULT.min_similarity)
        return S.pct(refused, len(sub))
    adjacent = subset("oos_adjacent")
    unrelated = subset("oos_unrelated")

    amb_scored = retrieve_top1(ambiguous)
    amb_refused = sum(1 for r in amb_scored if r["top1"] < config.DEFAULT.min_similarity)

    run_dir = runio.new_run_dir(TASK)
    runio.write_run_manifest(run_dir, config.RunManifest(task=TASK, started_utc=runio.utc_stamp()))
    runio.save_raw(run_dir, "per_question_top1", scored + amb_scored)
    runio.save_raw(run_dir, "misclassifications", misclass)

    calib = confidence_calibration(run_dir)

    n = len(scored)
    summary = {
        "n_scope": n, "underpowered": S.underpowered(n),
        "decision_at_shipped_threshold": {"threshold": config.DEFAULT.min_similarity, **at_shipped},
        "oos_refusal_rate": {"adjacent": adjacent, "unrelated": unrelated},
        "ambiguous_behaviour": {"n": len(amb_scored), "refused": S.pct(amb_refused, len(amb_scored)),
                                "note": "The tutor has no clarify path; it either answers or refuses."},
        "threshold_sweep": sw,
        "n_misclassified": len(misclass),
        "confidence_calibration": calib,
    }
    runio.save_raw(run_dir, "summary", summary)
    runio.update_results(TASK, summary)

    d = at_shipped
    print(f"  at shipped min_similarity={config.DEFAULT.min_similarity}: "
          f"P={d['precision']} R={d['recall']} F1={d['f1']} acc={d['accuracy']} "
          f"(tp={d['tp']} fp={d['fp']} tn={d['tn']} fn={d['fn']})")
    print(f"  OOS refusal: adjacent {adjacent['label']}  unrelated {unrelated['label']}")
    print(f"  ambiguous refused: {summary['ambiguous_behaviour']['refused']['label']}")
    print(f"  top1: in-scope {sw['in_scope_top1']}  OOS {sw['out_of_scope_top1']}")
    print(f"  separable={sw['separable']} recommended min_similarity={sw['recommended_min_similarity']} "
          f"(shipped {config.DEFAULT.min_similarity}); best-F1 grid {sw['best_f1']['threshold']} "
          f"F1={sw['best_f1']['f1']}")
    print(f"  misclassifications: {len(misclass)}")
    if calib.get("available"):
        print(f"  confidence vs correctness: point-biserial r={calib.get('point_biserial_r')} "
              f"(n={calib['n']}) -> calibration.png")
    else:
        print(f"  confidence calibration: {calib['note']}")
    print(f"raw -> {run_dir}")


if __name__ == "__main__":
    main()
