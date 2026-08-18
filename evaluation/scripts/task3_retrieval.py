"""Task 3 - retrieval quality on the in-scope benchmark. LLM-free (embedding +
FAISS only), so it is deterministic and STRONG: Hit Rate@1/3/5/10, MRR,
Recall@k, Precision@k, a per-category breakdown, and a grouped failure picture.

    backend/.venv/Scripts/python.exe -m evaluation.scripts.task3_retrieval
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from evaluation.harness import appctx, config, runio  # noqa: E402
from evaluation.harness import retrieval_metrics as RM  # noqa: E402
from evaluation.harness import stats as S  # noqa: E402

TASK = "task3_retrieval"
KS = [1, 3, 5, 10]
IN_SCOPE = {"in_scope_factual", "in_scope_multihop", "in_scope_inferential"}


def retrieve_all(items, top_k=10):
    from app.services import embeddings
    from app.services.store import get_vector_store

    vectors = get_vector_store()
    out = []
    for it in items:
        vec = embeddings.embed_texts([it["question"]])[0]
        chunks = vectors.search(vec, top_k, None)
        out.append({
            "id": it["id"], "category": it["category"], "question": it["question"],
            "expected": it["expected_locations"],
            "retrieved": [{"document_id": c["document_id"], "location": c["location"],
                           "score": float(c["score"])} for c in chunks],
        })
    return out


def score(results) -> dict:
    def agg(rs):
        n = len(rs)
        hit = {k: S.pct(sum(RM.hit_at_k(r["retrieved"], r["expected"], k) for r in rs), n) for k in KS}
        mrr = S.mean([RM.reciprocal_rank(r["retrieved"], r["expected"]) for r in rs])
        recall = {k: round(S.mean([RM.recall_at_k(r["retrieved"], r["expected"], k) for r in rs]), 4) for k in KS}
        prec = {k: round(S.mean([RM.precision_at_k(r["retrieved"], r["expected"], k) for r in rs]), 4) for k in KS}
        return {"n": n, "underpowered": S.underpowered(n),
                "hit_rate": {f"@{k}": hit[k] for k in KS}, "mrr": round(mrr, 4),
                "recall": {f"@{k}": recall[k] for k in KS}, "precision": {f"@{k}": prec[k] for k in KS}}

    overall = agg(results)
    by_cat = {}
    buckets = defaultdict(list)
    for r in results:
        buckets[r["category"]].append(r)
    for cat, rs in buckets.items():
        by_cat[cat] = agg(rs)
    return {"overall": overall, "by_category": by_cat}


def failure_analysis(results) -> dict:
    """Group the @10 misses by cause so the failure picture is diagnostic."""
    causes = defaultdict(list)
    for r in results:
        if RM.hit_at_k(r["retrieved"], r["expected"], 10):
            continue
        exp_docs = {e["document_id"] for e in r["expected"]}
        ret_docs = {x["document_id"] for x in r["retrieved"]}
        exp_locs = {(e["document_id"], e["location"]) for e in r["expected"]}
        ret_locs = {(x["document_id"], x["location"]) for x in r["retrieved"]}
        if not (exp_docs & ret_docs):
            cause = "wrong_document: none of the expected document's chunks retrieved at all"
        elif not (exp_locs & ret_locs):
            cause = "right_document_wrong_page: expected doc retrieved but not the ground-truth page"
        else:
            cause = "other"
        causes[cause].append({"id": r["id"], "category": r["category"], "question": r["question"],
                              "expected": [(e["document_id"], e["location"]) for e in r["expected"]],
                              "top_retrieved": [(x["document_id"], x["location"], round(x["score"], 3))
                                                for x in r["retrieved"][:3]]})
    return {cause: {"count": len(v), "examples": v} for cause, v in causes.items()}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--benchmark", default="benchmark.json",
                    help="Benchmark file in evaluation/benchmark/ (use validation_benchmark.json "
                         "to run against the hand-authored validation set).")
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
        sys.exit(f"Benchmark not found: {bench_path}. Run Task 2 or make_validation_benchmark.py first.")
    bench = json.loads(bench_path.read_text(encoding="utf-8"))
    in_scope = [it for it in bench["items"] if it["category"] in IN_SCOPE]
    print(f"\n=== TASK 3: RETRIEVAL === in-scope questions: {len(in_scope)}")

    results = retrieve_all(in_scope, top_k=10)
    scored = score(results)
    fails = failure_analysis(results)

    run_dir = runio.new_run_dir(TASK)
    runio.write_run_manifest(run_dir, config.RunManifest(task=TASK, started_utc=runio.utc_stamp()))
    runio.save_raw(run_dir, "per_question", results)
    runio.save_raw(run_dir, "failures", fails)

    summary = {"config": {"top_k_eval": 10, "embedding_model": config.EMBEDDING_MODEL},
               **scored, "failures": {k: v["count"] for k, v in fails.items()}}
    runio.save_raw(run_dir, "summary", summary)
    runio.update_results(TASK, summary)

    o = scored["overall"]
    print(f"  n={o['n']}{'  <-- UNDERPOWERED (<30)' if o['underpowered'] else ''}")
    for k in KS:
        print(f"  Hit@{k}: {o['hit_rate'][f'@{k}']['label']}   recall@{k}={o['recall'][f'@{k}']}  precision@{k}={o['precision'][f'@{k}']}")
    print(f"  MRR: {o['mrr']}")
    print("  by category (hit@5):")
    for cat, v in scored["by_category"].items():
        print(f"    {cat:22s} n={v['n']:2d} hit@5={v['hit_rate']['@5']['label']} mrr={v['mrr']}"
              f"{'  <-- underpowered' if v['underpowered'] else ''}")
    print("  failure causes:")
    for cause, v in fails.items():
        print(f"    {v['count']:2d}  {cause}")
    print(f"raw -> {run_dir}")


if __name__ == "__main__":
    main()
