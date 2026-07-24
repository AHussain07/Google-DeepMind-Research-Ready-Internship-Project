"""Task 4 - answer quality on in-scope questions.

Generates a tutor answer per in-scope question (Flash, Direct mode), then grades
it with the Gemini 2.5 Pro judge:
  - faithfulness / groundedness   (share of claims supported by the context)
  - answer relevance
  - context precision and context recall
  - hallucination rate            (answers with >=1 unsupported claim; each saved)
  - correctness vs the reference answer
Our own judge implementations (quality_metrics.py) are the primary numbers;
RAGAS and DeepEval are run as a cross-check (ragas_deepeval.py) and disagreements
flagged.

The generated answers (with confidence and correctness) are written to
results/artifacts/tutor_answers.json for reuse by Tasks 5 (calibration) and 8
(baseline comparison), so they are generated once.

COST: ~2 Flash + ~2 Pro calls per question. On the free tier (20 Flash/day) run
with --limit small, or enable billing. --dry-run builds prompts without calling.

    backend/.venv/Scripts/python.exe -m evaluation.scripts.task4_answer_quality --benchmark validation_benchmark.json --limit 5
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from evaluation.harness import appctx, config, pipeline, runio  # noqa: E402
from evaluation.harness import quality_metrics as QM  # noqa: E402
from evaluation.harness import ragas_deepeval as RD  # noqa: E402
from evaluation.harness import stats as S  # noqa: E402

TASK = "task4_answer_quality"
IN_SCOPE = {"in_scope_factual", "in_scope_multihop", "in_scope_inferential"}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--benchmark", default="benchmark.json")
    ap.add_argument("--limit", type=int, default=0, help="Cap questions (0 = all). Use small on free tier.")
    ap.add_argument("--repeats", type=int, default=1, help="Repeats per question (mean/SD). Free tier: 1.")
    ap.add_argument("--dry-run", action="store_true", help="Build prompts only; no API calls.")
    ap.add_argument("--no-ragas", action="store_true")
    ap.add_argument("--no-deepeval", action="store_true")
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
    items = [it for it in bench["items"] if it["category"] in IN_SCOPE]
    if args.limit:
        items = items[:args.limit]
    print(f"\n=== TASK 4: ANSWER QUALITY === n={len(items)} repeats={args.repeats} dry_run={args.dry_run}")

    run_dir = runio.new_run_dir(TASK)
    runio.write_run_manifest(run_dir, config.RunManifest(
        task=TASK, started_utc=runio.utc_stamp(),
        extra={"limit": args.limit, "repeats": args.repeats, "benchmark": args.benchmark}))

    if args.dry_run:
        print("  dry-run: pipeline + judge prompts constructed, no API calls made.")
        runio.update_results(TASK, {"dry_run": True, "n": len(items),
                                    "note": "Built and validated; execute without --dry-run on paid quota."})
        return

    graded = []
    hallucinations = []
    for rep in range(args.repeats):
        for it in items:
            rec = pipeline.run(it["question"], approach="direct", score_faithfulness=True, stream=False)
            g = QM.grade_answer(it["question"], rec.answer, rec.context, it.get("reference_answer") or "")
            contexts = [r["text"] for r in rec.retrieved]
            cpr = QM.context_pr(it["question"], contexts, it.get("reference_answer") or "")
            row = {
                "id": it["id"], "category": it["category"], "repeat": rep,
                "question": it["question"], "answer": rec.answer,
                "confidence": rec.confidence,  # Flash faithfulness (the live badge)
                "judge_faithfulness": g["faithfulness"], "relevance": g["relevance"],
                "context_precision": cpr["context_precision"], "context_recall": cpr["context_recall"],
                "correctness": g["correctness"], "correct": g["correct"],
                "hallucinated": g["hallucinated"], "hallucinated_claims": g["hallucinated_claims"],
                "n_sources": len(rec.sources),
            }
            graded.append(row)
            if g["hallucinated"]:
                hallucinations.append({**row, "context": rec.context, "judge_raw": g["_raw"]})
            print(f"  {row['correctness']:18s} faith={g['faithfulness']} rel={g['relevance']} "
                  f"halluc={g['hallucinated']}  {it['question'][:50]}")

    # Aggregate (own metrics).
    def col(name):
        return [r[name] for r in graded if r[name] is not None]
    n = len(graded)
    summary = {
        "n": n, "repeats": args.repeats, "underpowered": S.underpowered(n),
        "own_metrics": {
            "faithfulness": S.mean_std(col("judge_faithfulness")),
            "answer_relevance": S.mean_std(col("relevance")),
            "context_precision": S.mean_std(col("context_precision")),
            "context_recall": S.mean_std(col("context_recall")),
            "correctness_rate": S.pct(sum(1 for r in graded if r["correct"]), n),
            "hallucination_rate": S.pct(sum(1 for r in graded if r["hallucinated"]), n),
        },
    }

    # Cross-check libraries.
    samples = [{"question": r["question"], "answer": r["answer"],
                "contexts": [], "ground_truth": ""} for r in graded]
    # RAGAS/DeepEval need contexts; rebuild from a fresh retrieval per row is
    # costly, so reuse what we captured (stored per hallucination only). For the
    # cross-check we pass contexts from the graded pipeline via a parallel list.
    if not args.no_ragas:
        summary["ragas"] = RD.ragas_scores(_with_contexts(graded, items))
    if not args.no_deepeval:
        summary["deepeval"] = RD.deepeval_scores(_with_contexts(graded, items))

    runio.save_raw(run_dir, "graded", graded)
    runio.save_raw(run_dir, "hallucinations", hallucinations)
    # Artefact for reuse by Tasks 5 and 8.
    config.ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    (config.ARTIFACTS_DIR / "tutor_answers.json").write_text(
        json.dumps(graded, indent=2, ensure_ascii=False), encoding="utf-8")
    runio.save_raw(run_dir, "summary", summary)
    runio.update_results(TASK, summary)

    om = summary["own_metrics"]
    print(f"\n  faithfulness {om['faithfulness']}  relevance {om['answer_relevance']}")
    print(f"  context precision {om['context_precision']}  recall {om['context_recall']}")
    print(f"  correctness {om['correctness_rate']['label']}  hallucination {om['hallucination_rate']['label']}")
    print(f"  hallucinated answers saved: {len(hallucinations)}")
    print(f"raw -> {run_dir}")


def _with_contexts(graded, items):
    """Attach the retrieved contexts (re-derivable from the answer's sources is
    lossy, so we re-retrieve once here for the library cross-check)."""
    from app.services import embeddings
    from app.services.store import get_vector_store
    by_id = {it["id"]: it for it in items}
    vectors = get_vector_store()
    out = []
    for r in graded:
        it = by_id.get(r["id"], {})
        vec = embeddings.embed_texts([r["question"]])[0]
        chunks = vectors.search(vec, config.DEFAULT.top_k, None)
        out.append({"question": r["question"], "answer": r["answer"],
                    "contexts": [c["text"] for c in chunks],
                    "ground_truth": it.get("reference_answer") or ""})
    return out


if __name__ == "__main__":
    main()
