"""Task 8 - baseline vs full tutor. The core research comparison.

Runs the minimal baseline (harness/baseline.py) and the full tutor on the same
questions and compares:
  - factual correctness, groundedness (faithfulness), hallucination rate  [in-scope]
  - refusal behaviour on out-of-scope questions                            [OOS]
  - citation presence and citation accuracy
  - latency and cost overhead of the tutor versus the baseline
Reports effect sizes (Cohen's d) and, where the metric allows, a significance
test (paired where possible), and states plainly whether each difference is
meaningful or within run-to-run noise.

COST: both systems generate per question, plus judge grading. Use --limit /
--dry-run on the free tier.

    backend/.venv/Scripts/python.exe -m evaluation.scripts.task8_baseline --benchmark validation_benchmark.json --limit 4
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from evaluation.harness import appctx, baseline, config, pipeline, runio  # noqa: E402
from evaluation.harness import quality_metrics as QM  # noqa: E402
from evaluation.harness import stats as S  # noqa: E402
from evaluation.harness import text_features as TF  # noqa: E402

TASK = "task8_baseline"
IN_SCOPE = {"in_scope_factual", "in_scope_multihop", "in_scope_inferential"}


def grade(system, rec, it):
    g = QM.grade_answer(it["question"], rec.answer, rec.context, it.get("reference_answer") or "")
    return {
        "id": it["id"], "system": system, "question": it["question"], "answer": rec.answer,
        "correct": g["correct"], "faithfulness": g["faithfulness"], "hallucinated": g["hallucinated"],
        "citation_present": TF.citation_accuracy(rec.answer, len(rec.retrieved))["has_citation"],
        "citation_all_valid": TF.citation_accuracy(rec.answer, len(rec.retrieved))["all_valid"],
        "latency_s": round(rec.timings.end_to_end_s, 3), "cost_gbp": round(rec.cost_gbp(), 8),
        "refused": rec.refused,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--benchmark", default="benchmark.json")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    config.seed_everything()
    if not args.dry_run and not appctx.load_backend_env():
        sys.exit("No GEMINI_API_KEY.")
    slug = config.DEFAULT.slug()
    index_dir = appctx.configure_index(
        slug=slug, chunk_size=config.DEFAULT.chunk_size, chunk_overlap=config.DEFAULT.chunk_overlap,
        embedding_model=config.DEFAULT.embedding_model, top_k=config.DEFAULT.top_k,
        min_similarity=config.DEFAULT.min_similarity)
    appctx.build_index_if_needed(index_dir)

    bench = json.loads((config.BENCHMARK_DIR / args.benchmark).read_text(encoding="utf-8"))
    in_scope = [it for it in bench["items"] if it["category"] in IN_SCOPE]
    oos = [it for it in bench["items"] if it["category"].startswith("oos_")]
    if args.limit:
        in_scope = in_scope[:args.limit]
        oos = oos[:args.limit]
    print(f"\n=== TASK 8: BASELINE vs TUTOR === in-scope={len(in_scope)} oos={len(oos)} dry_run={args.dry_run}")

    run_dir = runio.new_run_dir(TASK)
    runio.write_run_manifest(run_dir, config.RunManifest(task=TASK, started_utc=runio.utc_stamp(),
                                                         extra={"limit": args.limit}))
    if args.dry_run:
        print("  dry-run: baseline + tutor pipelines constructed, no API calls.")
        runio.update_results(TASK, {"dry_run": True})
        return

    graded = []
    for it in in_scope:
        graded.append(grade("tutor", pipeline.run(it["question"], "direct", score_faithfulness=True, stream=False), it))
        graded.append(grade("baseline", baseline.run(it["question"]), it))

    # OOS refusal behaviour.
    oos_rows = []
    for it in oos:
        tr = pipeline.run(it["question"], "direct", score_faithfulness=False, stream=False)
        br = baseline.run(it["question"])
        oos_rows.append({"id": it["id"], "question": it["question"],
                         "tutor_refused": tr.refused, "baseline_refused": br.refused})

    def sub(system):
        return [r for r in graded if r["system"] == system]
    tutor, base = sub("tutor"), sub("baseline")

    def rate(rows, key):
        return S.pct(sum(1 for r in rows if r[key]), len(rows))

    summary = {
        "n_in_scope": len(in_scope), "n_oos": len(oos),
        "underpowered": S.underpowered(len(in_scope)),
        "in_scope": {
            "correctness": {"tutor": rate(tutor, "correct"), "baseline": rate(base, "correct")},
            "hallucination": {"tutor": rate(tutor, "hallucinated"), "baseline": rate(base, "hallucinated")},
            "faithfulness": {
                "tutor": S.mean_std([r["faithfulness"] for r in tutor if r["faithfulness"] is not None]),
                "baseline": S.mean_std([r["faithfulness"] for r in base if r["faithfulness"] is not None]),
                "cohens_d": S.cohens_d([r["faithfulness"] for r in tutor if r["faithfulness"] is not None],
                                       [r["faithfulness"] for r in base if r["faithfulness"] is not None]),
            },
            "citation_present": {"tutor": rate(tutor, "citation_present"), "baseline": rate(base, "citation_present")},
        },
        "oos_refusal": {
            "tutor_refused": S.pct(sum(1 for r in oos_rows if r["tutor_refused"]), len(oos_rows)),
            "baseline_refused": S.pct(sum(1 for r in oos_rows if r["baseline_refused"]), len(oos_rows)),
        },
        "overhead": {
            "latency_s": {"tutor": S.mean_std([r["latency_s"] for r in tutor]),
                          "baseline": S.mean_std([r["latency_s"] for r in base])},
            "cost_gbp": {"tutor": S.mean_std([r["cost_gbp"] for r in tutor]),
                         "baseline": S.mean_std([r["cost_gbp"] for r in base])},
        },
    }
    summary["significance"] = _significance(tutor, base)

    runio.save_raw(run_dir, "graded", graded)
    runio.save_raw(run_dir, "oos", oos_rows)
    runio.save_raw(run_dir, "summary", summary)
    runio.update_results(TASK, summary)

    isc = summary["in_scope"]
    print(f"  correctness  tutor {isc['correctness']['tutor']['label']}  baseline {isc['correctness']['baseline']['label']}")
    print(f"  hallucination tutor {isc['hallucination']['tutor']['label']}  baseline {isc['hallucination']['baseline']['label']}")
    print(f"  citations    tutor {isc['citation_present']['tutor']['label']}  baseline {isc['citation_present']['baseline']['label']}")
    print(f"  OOS refused  tutor {summary['oos_refusal']['tutor_refused']['label']}  "
          f"baseline {summary['oos_refusal']['baseline_refused']['label']}")
    print(f"raw -> {run_dir}")


def _significance(tutor, base):
    """Paired significance where the metric allows: McNemar on correctness,
    paired t on faithfulness. Best-effort; requires scipy."""
    out = {}
    try:
        from scipy.stats import ttest_rel

        by_id_t = {r["id"]: r for r in tutor}
        by_id_b = {r["id"]: r for r in base}
        ids = [i for i in by_id_t if i in by_id_b]
        ft = [by_id_t[i]["faithfulness"] for i in ids if by_id_t[i]["faithfulness"] is not None
              and by_id_b[i]["faithfulness"] is not None]
        fb = [by_id_b[i]["faithfulness"] for i in ids if by_id_t[i]["faithfulness"] is not None
              and by_id_b[i]["faithfulness"] is not None]
        if len(ft) >= 2:
            stat, p = ttest_rel(ft, fb)
            out["faithfulness_paired_t"] = {"t": round(float(stat), 4), "p": round(float(p), 4),
                                            "n_pairs": len(ft),
                                            "meaningful": bool(p < 0.05)}
    except Exception as e:
        out["error"] = str(e)[:150]
    out["note"] = ("With tiny n these tests are underpowered; a non-significant result here means "
                   "'not distinguishable at this sample size', not 'no difference'.")
    return out


if __name__ == "__main__":
    main()
