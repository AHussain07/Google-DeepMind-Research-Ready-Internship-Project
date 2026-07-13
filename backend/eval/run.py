"""Evaluation harness for the RAG tutor.

Reports three things, matching the three ways the system can fail a student:

  Retrieval   -- does the right slide come back at all, and does it come back
                 first? (hit rate, recall@k, MRR)
  Refusal     -- does the similarity threshold separate answerable questions
                 from out-of-scope ones? Swept across thresholds so
                 MIN_SIMILARITY can be chosen from evidence rather than picked.
  Faithfulness-- of the answers it does give, what share of their claims are
                 supported by the retrieved context? This reuses
                 confidence.faithfulness_score, the same function that produces
                 the live confidence badge, so the offline metric and the
                 number shown to the student are the same construct.

The corpus is ingested into a throwaway index, so a run never touches the
real uploads, FAISS index or records.

Usage, from backend/ with the venv active:

    python -m eval.run --corpus data/uploads/<file>.pptx
    python -m eval.run --corpus <file> --with-generation   # adds faithfulness
    python -m eval.run --corpus <file> --sweep-only        # threshold sweep only

Retrieval and the sweep need only the embedding model. --with-generation calls
Gemini once per in-scope question (twice with faithfulness on), so it costs
quota; it is off by default.
"""

import argparse
import json
import os
import sys
import tempfile
from pathlib import Path

# A throwaway data dir, set before app.config is imported so the real index is
# never touched.
_EVAL_DIR = Path(tempfile.mkdtemp(prefix="studybot-eval-"))
os.environ["DATA_DIR"] = str(_EVAL_DIR)
os.environ["EAGER_LOAD_EMBEDDINGS"] = "false"

from app.config import get_settings  # noqa: E402
from app.services import generation, ingestion  # noqa: E402
from app.services.store import get_record_store, get_vector_store  # noqa: E402

from .metrics import hit, mean, reciprocal_rank, score_refusals  # noqa: E402

# Thresholds to sweep, finer through the 0.40-0.55 band where the in-scope and
# out-of-scope score distributions actually meet.
SWEEP = [
    0.0, 0.10, 0.20, 0.25, 0.30, 0.35, 0.40,
    0.42, 0.44, 0.46, 0.48, 0.50, 0.52, 0.54,
    0.60, 0.70,
]

QUESTIONS_PATH = Path(__file__).parent / "questions.json"
RESULTS_DIR = Path(__file__).parent / "results"


def ingest_corpus(corpus: Path) -> None:
    """Index the corpus into the throwaway store, reusing the real ingestion
    path so the evaluation sees exactly the chunks the app would."""
    if not corpus.exists():
        sys.exit(f"Corpus not found: {corpus}")

    extension = corpus.suffix.lower()
    if extension not in {".pdf", ".pptx"}:
        sys.exit(f"Corpus must be a .pdf or .pptx, got {extension}")

    records = get_record_store()
    doc = records.create_document(
        filename=corpus.name,
        doc_type="pdf" if extension == ".pdf" else "pptx",
        path=str(corpus),
    )

    print(f"Indexing {corpus.name} (this loads BGE-M3, and is slow the first time)...")
    ingestion.ingest_document(doc["id"])

    reloaded = records.get_document(doc["id"])
    if reloaded["status"] != "ready":
        sys.exit(f"Ingestion failed: {reloaded.get('error')}")

    print(f"Indexed {get_vector_store().index.ntotal} chunks.\n")


def retrieve_all(questions: list[dict], top_k: int) -> list[dict]:
    """Retrieve once per question and keep the raw results, so the threshold
    sweep can re-score without paying for retrieval again."""
    from app.services import retrieval

    results = []
    for item in questions:
        chunks = retrieval.retrieve(item["question"], document_ids=None)
        results.append(
            {
                "question": item["question"],
                "expected": item.get("expected", []),
                "locations": [c["location"] for c in chunks[:top_k]],
                "scores": [c["score"] for c in chunks[:top_k]],
                "chunks": chunks[:top_k],
            }
        )
    return results


def report_retrieval(results: list[dict], top_k: int) -> dict:
    hits = [hit(r["locations"], r["expected"]) for r in results]
    rrs = [reciprocal_rank(r["locations"], r["expected"]) for r in results]

    # Recall@k for k = 1..top_k, to show how quickly the right slide appears.
    by_k = {}
    for k in range(1, top_k + 1):
        by_k[k] = mean(
            [1.0 if hit(r["locations"][:k], r["expected"]) else 0.0 for r in results]
        )

    print("RETRIEVAL")
    print(f"  Questions:      {len(results)}")
    print(f"  Hit rate @{top_k}:    {mean([1.0 if h else 0.0 for h in hits]):.3f}")
    print(f"  MRR:            {mean(rrs):.3f}")
    for k, value in by_k.items():
        print(f"  Hit rate @{k}:     {value:.3f}")

    misses = [r["question"] for r, h in zip(results, hits, strict=True) if not h]
    if misses:
        print(f"\n  Missed ({len(misses)}):")
        for question in misses:
            print(f"    - {question}")
    print()

    return {
        "questions": len(results),
        "hit_rate": mean([1.0 if h else 0.0 for h in hits]),
        "mrr": mean(rrs),
        "hit_rate_by_k": by_k,
        "misses": misses,
    }


def report_sweep(in_scope: list[dict], out_of_scope: list[dict]) -> dict:
    """Sweep MIN_SIMILARITY and score how well each threshold separates the two
    sets. The tutor refuses when no retrieved chunk clears the threshold, which
    is exactly the rule in generation.answer_question."""
    print("REFUSAL THRESHOLD SWEEP")
    print("  (refusing is the positive class)")
    print()
    print("  thresh  precision  recall     F1    accuracy  answered  refused")
    print("  " + "-" * 62)

    rows = []
    for threshold in SWEEP:
        predictions = []
        for result in in_scope:
            refused = not result["scores"] or max(result["scores"]) < threshold
            predictions.append((refused, False))  # should not refuse
        for result in out_of_scope:
            refused = not result["scores"] or max(result["scores"]) < threshold
            predictions.append((refused, True))  # should refuse

        scores = score_refusals(predictions)
        answered_in_scope = sum(
            1 for r in in_scope if r["scores"] and max(r["scores"]) >= threshold
        )
        refused_out = sum(
            1 for r in out_of_scope if not r["scores"] or max(r["scores"]) < threshold
        )

        print(
            f"  {threshold:.2f}    {scores.precision:.3f}      {scores.recall:.3f}   "
            f"{scores.f1:.3f}   {scores.accuracy:.3f}     "
            f"{answered_in_scope}/{len(in_scope)}     {refused_out}/{len(out_of_scope)}"
        )
        rows.append(
            {
                "threshold": threshold,
                "precision": scores.precision,
                "recall": scores.recall,
                "f1": scores.f1,
                "accuracy": scores.accuracy,
                "in_scope_answered": answered_in_scope,
                "out_of_scope_refused": refused_out,
            }
        )

    best = max(rows, key=lambda r: r["f1"])
    current = get_settings().min_similarity
    print()
    print(f"  Best F1 on the grid: threshold {best['threshold']:.2f} (F1 {best['f1']:.3f})")
    print(f"  MIN_SIMILARITY is currently {current:.2f}")
    print()

    # The score distributions are what actually justify a threshold. Picking the
    # best grid point is not enough: any threshold inside the gap between the
    # two distributions scores identically, so the defensible choice is the one
    # furthest from both, which tolerates unseen questions on either side.
    in_max = [max(r["scores"]) for r in in_scope if r["scores"]]
    out_max = [max(r["scores"]) for r in out_of_scope if r["scores"]]

    recommendation = None
    if in_max and out_max:
        lowest_in_scope = min(in_max)
        highest_out_of_scope = max(out_max)
        margin = lowest_in_scope - highest_out_of_scope

        print("  Top-1 similarity distribution")
        print(f"    in scope:     min {lowest_in_scope:.3f}  mean {mean(in_max):.3f}  max {max(in_max):.3f}")
        print(f"    out of scope: min {min(out_max):.3f}  mean {mean(out_max):.3f}  max {highest_out_of_scope:.3f}")
        print()

        if margin > 0:
            recommendation = round((lowest_in_scope + highest_out_of_scope) / 2, 2)
            print(f"    The two sets are separable: gap {margin:.3f}")
            print(f"    ({highest_out_of_scope:.3f} .. {lowest_in_scope:.3f}). Any threshold in")
            print("    that gap answers every in-scope question and refuses every")
            print("    out-of-scope one, so the midpoint maximises the margin.")
            print()
            print(f"    RECOMMENDED MIN_SIMILARITY: {recommendation:.2f}   (currently {current:.2f})")
            if current <= highest_out_of_scope:
                print()
                print(f"    WARNING: at {current:.2f} the threshold is below the highest")
                print(f"    out-of-scope score ({highest_out_of_scope:.3f}), so it refuses")
                print("    nothing. The tutor will answer out-of-scope questions from")
                print("    whatever loosely related chunks come back.")
        else:
            print(f"    The sets overlap by {-margin:.3f}; no threshold separates them")
            print("    perfectly. Use the best-F1 grid point above and accept the errors.")
        print()

    return {
        "sweep": rows,
        "best_f1": best,
        "current_min_similarity": current,
        "recommended_min_similarity": recommendation,
        "in_scope_top1": {"min": min(in_max), "mean": mean(in_max), "max": max(in_max)}
        if in_max
        else None,
        "out_of_scope_top1": {"min": min(out_max), "mean": mean(out_max), "max": max(out_max)}
        if out_max
        else None,
    }


def report_generation(in_scope: list[dict]) -> dict:
    """Generate an answer per in-scope question and score its faithfulness with
    the same function that drives the live confidence badge."""
    print("GENERATION (faithfulness)")
    print("  Calling Gemini once per question, plus once per answer to score it.")
    print()

    confidences: list[int] = []
    refusals = 0
    unscored = 0

    for result in in_scope:
        answer, sources, score, _strength = generation.answer_question(
            question=result["question"],
            approach="direct",
            history=[],
            document_ids=None,
        )
        if generation.is_refusal(answer):
            refusals += 1
            print(f"  refused   {result['question'][:58]}")
            continue
        if score is None:
            unscored += 1
            print(f"  unscored  {result['question'][:58]}")
            continue

        confidences.append(score)
        cited = len(sources)
        print(f"  {score:3d}%      {result['question'][:58]}  ({cited} source(s))")

    print()
    if confidences:
        print(f"  Mean faithfulness: {mean([float(c) for c in confidences]):.1f}%")
        print(f"  Fully faithful:    {sum(1 for c in confidences if c == 100)}/{len(confidences)}")
    print(f"  Refused:           {refusals}/{len(in_scope)}  (in-scope questions it declined)")
    if unscored:
        print(f"  Unscored:          {unscored}")
    print()

    return {
        "mean_faithfulness": mean([float(c) for c in confidences]) if confidences else None,
        "scored": len(confidences),
        "refused": refusals,
        "unscored": unscored,
        "confidences": confidences,
    }


def plot_sweep(rows: list[dict], path: Path) -> None:
    """Threshold sweep figure. Optional: skipped when matplotlib is absent."""
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("  (matplotlib not installed, skipping the plot)")
        return

    thresholds = [r["threshold"] for r in rows]
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(thresholds, [r["precision"] for r in rows], marker="o", label="Precision")
    ax.plot(thresholds, [r["recall"] for r in rows], marker="s", label="Recall")
    ax.plot(thresholds, [r["f1"] for r in rows], marker="^", label="F1", linewidth=2)

    current = get_settings().min_similarity
    ax.axvline(current, linestyle="--", color="grey", alpha=0.8)
    ax.text(current, 0.02, f" MIN_SIMILARITY={current:.2f}", fontsize=8, color="grey")

    ax.set_xlabel("MIN_SIMILARITY threshold (cosine)")
    ax.set_ylabel("Score")
    ax.set_title("Refusing out-of-scope questions, by similarity threshold")
    ax.set_ylim(-0.02, 1.05)
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    print(f"  Plot written to {path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate the RAG tutor.")
    parser.add_argument(
        "--corpus",
        required=True,
        type=Path,
        help="The PDF or PPTX the gold set was written against.",
    )
    parser.add_argument(
        "--questions", type=Path, default=QUESTIONS_PATH, help="Gold set JSON."
    )
    parser.add_argument(
        "--with-generation",
        action="store_true",
        help="Also generate answers and score faithfulness. Costs Gemini quota.",
    )
    parser.add_argument(
        "--sweep-only", action="store_true", help="Only run the threshold sweep."
    )
    args = parser.parse_args()

    gold = json.loads(args.questions.read_text(encoding="utf-8"))
    settings = get_settings()
    top_k = settings.top_k

    print()
    print("=" * 66)
    print(f"  RAG evaluation: {args.corpus.name}")
    print(f"  top_k={top_k}  min_similarity={settings.min_similarity}")
    print(f"  embedding_model={settings.embedding_model}")
    print("=" * 66)
    print()

    ingest_corpus(args.corpus)

    in_scope = retrieve_all(gold["in_scope"], top_k)
    out_of_scope = retrieve_all(gold["out_of_scope"], top_k)

    report: dict = {
        "corpus": args.corpus.name,
        "top_k": top_k,
        "embedding_model": settings.embedding_model,
    }

    if not args.sweep_only:
        report["retrieval"] = report_retrieval(in_scope, top_k)

    report["refusal"] = report_sweep(in_scope, out_of_scope)

    if args.with_generation:
        report["generation"] = report_generation(in_scope)

    RESULTS_DIR.mkdir(exist_ok=True)
    results_path = RESULTS_DIR / "results.json"
    results_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"  Results written to {results_path}")
    plot_sweep(report["refusal"]["sweep"], RESULTS_DIR / "threshold_sweep.png")
    print()


if __name__ == "__main__":
    main()
