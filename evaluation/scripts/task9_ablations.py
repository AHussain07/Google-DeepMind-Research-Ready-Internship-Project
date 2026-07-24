"""Task 9 - ablations, one variable at a time, on retrieval quality.

Retrieval-side ablations are LLM-free, so they run for real now:
  - chunk size / overlap   (rebuild the index at each setting, re-retrieve)
  - top-k                  (3 / 5 / 10 on the default index)
  - embedding model        (BGE-M3 vs a lighter alternative, same chunks)
  - reranking              (cross-encoder rerank of the top-10)

For each axis it reports Hit@1/3/5/10 and MRR on the in-scope benchmark, the
best configuration, and the delta versus the current default. The answer-quality
effect of each axis needs generation and is left for the paid run (Task 4 wired
per-config); this task establishes the retrieval half, which is where chunk
size, k, embeddings and reranking mostly act.

Indexes for the alternate embedding model and the reranker download small models
on first use; if a download fails the ablation is skipped with a recorded note.

    backend/.venv/Scripts/python.exe -m evaluation.scripts.task9_ablations --benchmark validation_benchmark.json
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from evaluation.harness import appctx, config, runio  # noqa: E402
from evaluation.harness import retrieval_metrics as RM  # noqa: E402
from evaluation.harness import stats as S  # noqa: E402

TASK = "task9_ablations"
KS = [1, 3, 5, 10]
IN_SCOPE = {"in_scope_factual", "in_scope_multihop", "in_scope_inferential"}
ALT_EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"  # 384-dim, ~80 MB
RERANKER = "cross-encoder/ms-marco-MiniLM-L-6-v2"

_MODELS: dict = {}


def _st_model(name):
    if name not in _MODELS:
        import os
        # The default model is cached; load it offline. Alternates may download.
        if name == config.EMBEDDING_MODEL:
            os.environ["HF_HUB_OFFLINE"] = "1"
            os.environ["TRANSFORMERS_OFFLINE"] = "1"
        else:
            os.environ.pop("HF_HUB_OFFLINE", None)
            os.environ.pop("TRANSFORMERS_OFFLINE", None)
        from sentence_transformers import SentenceTransformer
        _MODELS[name] = SentenceTransformer(name)
    return _MODELS[name]


def load_index(index_dir: Path):
    import faiss
    idx = faiss.read_index(str(index_dir / "faiss.index"))
    chunks = json.loads((index_dir / "chunks.json").read_text(encoding="utf-8"))["chunks"]
    # faiss id -> meta
    id2meta = {int(k): v for k, v in chunks.items()}
    return idx, id2meta


def retrieve(idx, id2meta, model_name, questions, top_k=10):
    model = _st_model(model_name)
    out = []
    for it in questions:
        vec = model.encode([it["question"]], normalize_embeddings=True)
        vec = np.asarray(vec, dtype="float32")
        scores, ids = idx.search(vec, min(top_k, idx.ntotal))
        retrieved = []
        for sc, cid in zip(scores[0].tolist(), ids[0].tolist()):
            if cid == -1 or cid not in id2meta:
                continue
            m = id2meta[cid]
            retrieved.append({"document_id": m["document_id"], "location": m["location"],
                              "score": float(sc), "text": m["text"]})
        out.append({**it, "retrieved": retrieved})
    return out


def score(results) -> dict:
    n = len(results)
    hit = {k: S.pct(sum(RM.hit_at_k(r["retrieved"], r["expected_locations"], k) for r in results), n) for k in KS}
    mrr = S.mean([RM.reciprocal_rank(r["retrieved"], r["expected_locations"]) for r in results])
    return {"n": n, "underpowered": S.underpowered(n),
            "hit_rate": {f"@{k}": hit[k]["label"] for k in KS},
            "hit_rate_pct": {f"@{k}": hit[k]["pct"] for k in KS}, "mrr": round(mrr, 4)}


def build_variant(slug, chunk_size, chunk_overlap) -> Path | None:
    out = subprocess.run(
        [sys.executable, "-m", "evaluation.harness.build_worker", "--slug", slug,
         "--chunk-size", str(chunk_size), "--chunk-overlap", str(chunk_overlap)],
        capture_output=True, text=True, cwd=str(_REPO_ROOT))
    d = config.INDEX_ROOT / slug
    return d if (d / "faiss.index").exists() else None


def rerank(results, top_k_in=10):
    """Cross-encoder rerank of the retrieved top-k by (query, chunk_text)
    relevance, then reorder. Recomputing rank-sensitive metrics (Hit@1, MRR) on
    the reordered list is the point: reranking should improve early precision."""
    from sentence_transformers import CrossEncoder
    ce = CrossEncoder(RERANKER)
    out = []
    for r in results:
        cand = r["retrieved"][:top_k_in]
        if not cand:
            out.append({**r, "retrieved": []})
            continue
        pairs = [[r["question"], c["text"]] for c in cand]
        ce_scores = ce.predict(pairs)
        order = sorted(range(len(cand)), key=lambda i: -float(ce_scores[i]))
        out.append({**r, "retrieved": [cand[i] for i in order]})
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--benchmark", default="benchmark.json")
    ap.add_argument("--skip-chunk-builds", action="store_true",
                    help="Skip rebuilding chunk-size variant indexes (slow, ~5 min each).")
    ap.add_argument("--skip-alt-embed", action="store_true")
    args = ap.parse_args()

    config.seed_everything()
    appctx.load_backend_env()

    default_dir = config.INDEX_ROOT / config.DEFAULT.slug()
    if not (default_dir / "faiss.index").exists():
        # Ensure the default exists (build via worker).
        build_variant(config.DEFAULT.slug(), config.DEFAULT.chunk_size, config.DEFAULT.chunk_overlap)

    bench = json.loads((config.BENCHMARK_DIR / args.benchmark).read_text(encoding="utf-8"))
    in_scope = [it for it in bench["items"] if it["category"] in IN_SCOPE]
    print(f"\n=== TASK 9: ABLATIONS === in-scope questions: {len(in_scope)}")

    results: dict = {"benchmark": args.benchmark, "n_in_scope": len(in_scope),
                     "underpowered": S.underpowered(len(in_scope)), "axes": {}}

    # --- default baseline -----------------------------------------------------
    idx, id2meta = load_index(default_dir)
    base = score(retrieve(idx, id2meta, config.EMBEDDING_MODEL, in_scope))
    results["default"] = {"config": config.DEFAULT.slug(), **base}
    print(f"  default ({config.DEFAULT.slug()}): hit@5={base['hit_rate']['@5']} MRR={base['mrr']}")

    # --- top-k ablation (default index, vary k) -------------------------------
    topk_rows = {}
    retrieved10 = retrieve(idx, id2meta, config.EMBEDDING_MODEL, in_scope, top_k=10)
    for k in [3, 5, 10]:
        n = len(retrieved10)
        hitk = S.pct(sum(RM.hit_at_k(r["retrieved"], r["expected_locations"], k) for r in retrieved10), n)
        mrrk = S.mean([RM.reciprocal_rank(r["retrieved"][:k], r["expected_locations"]) for r in retrieved10])
        topk_rows[f"k={k}"] = {"hit_rate": hitk["label"], "mrr": round(mrrk, 4)}
    results["axes"]["top_k"] = {"rows": topk_rows,
                                "note": "Higher k trivially cannot lower hit@k; trade-off is answer precision/noise, scored in the paid run."}
    print(f"  top-k: {topk_rows}")

    # --- chunk size / overlap -------------------------------------------------
    if not args.skip_chunk_builds:
        variants = [("cs256_ov43", 256, 43), ("cs512_ov85", 512, 85), ("cs1024_ov170", 1024, 170)]
        rows = {}
        for slug, cs, ov in variants:
            print(f"  building {slug} (this re-embeds the corpus, ~5 min)...")
            d = build_variant(slug, cs, ov)
            if d is None:
                rows[slug] = {"error": "build failed"}
                continue
            vi, vm = load_index(d)
            rows[slug] = score(retrieve(vi, vm, config.EMBEDDING_MODEL, in_scope))
        rows[config.DEFAULT.slug()] = base
        best = max((k for k in rows if "hit_rate_pct" in rows[k]),
                   key=lambda k: (rows[k]["hit_rate_pct"]["@5"], rows[k]["mrr"]), default=None)
        results["axes"]["chunk_size"] = {"rows": rows, "best": best,
            "note": "This corpus is slide-sparse (~1 page per chunk), so chunk size has limited room to act; "
                    "overlap never fires at the default size because chunks do not cross page boundaries."}
        print(f"  chunk-size best: {best}")
    else:
        results["axes"]["chunk_size"] = {"skipped": True}

    # --- embedding model ------------------------------------------------------
    if not args.skip_alt_embed:
        try:
            print(f"  embedding-model ablation: re-embedding default chunks with {ALT_EMBED_MODEL}...")
            alt = _build_inmemory_index(id2meta, ALT_EMBED_MODEL)
            alt_score = score(retrieve(alt["idx"], alt["id2meta"], ALT_EMBED_MODEL, in_scope))
            results["axes"]["embedding_model"] = {
                "default_BGE-M3": base, ALT_EMBED_MODEL: alt_score,
                "note": "Controlled: identical chunks, only the embedding model differs."}
            print(f"    {ALT_EMBED_MODEL}: hit@5={alt_score['hit_rate']['@5']} MRR={alt_score['mrr']} "
                  f"vs default hit@5={base['hit_rate']['@5']} MRR={base['mrr']}")
        except Exception as e:
            results["axes"]["embedding_model"] = {"skipped": True, "reason": str(e)[:200]}
            print(f"    skipped: {str(e)[:120]}")
    else:
        results["axes"]["embedding_model"] = {"skipped": True}

    # --- reranking (LLM-free cross-encoder) -----------------------------------
    try:
        print(f"  reranking ablation: cross-encoder {RERANKER} over top-10...")
        reranked = rerank(retrieved10, top_k_in=10)
        before = {"hit@1": S.pct(sum(RM.hit_at_k(r["retrieved"], r["expected_locations"], 1) for r in retrieved10), len(retrieved10))["label"],
                  "mrr": round(S.mean([RM.reciprocal_rank(r["retrieved"], r["expected_locations"]) for r in retrieved10]), 4)}
        after = {"hit@1": S.pct(sum(RM.hit_at_k(r["retrieved"], r["expected_locations"], 1) for r in reranked), len(reranked))["label"],
                 "mrr": round(S.mean([RM.reciprocal_rank(r["retrieved"], r["expected_locations"]) for r in reranked]), 4)}
        results["axes"]["reranking"] = {"reranker": RERANKER, "before": before, "after": after,
            "note": "Rerank reorders the retrieved top-10; only rank-sensitive metrics (Hit@1, MRR) change."}
        print(f"    before {before} -> after {after}")
    except Exception as e:
        results["axes"]["reranking"] = {"skipped": True, "reason": str(e)[:200]}
        print(f"    skipped: {str(e)[:120]}")

    run_dir = runio.new_run_dir(TASK)
    runio.write_run_manifest(run_dir, config.RunManifest(task=TASK, started_utc=runio.utc_stamp()))
    runio.save_raw(run_dir, "ablations", results)
    runio.update_results(TASK, results)
    print(f"raw -> {run_dir}")


def _build_inmemory_index(id2meta, model_name):
    """Re-embed the existing chunk texts with an alternate model into a fresh
    FAISS index of the right dimension (controlled embedding-model comparison)."""
    import faiss
    model = _st_model(model_name)
    items = sorted(id2meta.items())
    texts = [m["text"] for _, m in items]
    vecs = np.asarray(model.encode(texts, normalize_embeddings=True, batch_size=32), dtype="float32")
    dim = vecs.shape[1]
    idx = faiss.IndexIDMap2(faiss.IndexFlatIP(dim))
    ids = np.asarray([cid for cid, _ in items], dtype="int64")
    idx.add_with_ids(vecs, ids)
    return {"idx": idx, "id2meta": {cid: m for cid, m in items}}


if __name__ == "__main__":
    main()
