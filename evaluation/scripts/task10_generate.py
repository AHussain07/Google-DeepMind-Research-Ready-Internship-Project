"""Task 10 - evaluate the Generate feature (study material).

Generates each material type the app supports - summary, flashcards, FAQ, study
guide - from sampled module documents using the app's own generator, then scores
each with the Gemini 2.5 Pro judge for:
  - factual accuracy against the source material (supported vs total claims)
  - hallucination rate (reported SEPARATELY from the QA path in Task 4)
  - topic coverage of the source document

Note: the app has four generators; the brief's "concept maps" are not a separate
generator - flashcards embed Mermaid diagrams. This is stated rather than faked.

COST: one Flash generation + one Pro grading per (document x material type). Use
--docs / --types small on the free tier, or --dry-run.

    backend/.venv/Scripts/python.exe -m evaluation.scripts.task10_generate --docs 2 --dry-run
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from evaluation.harness import appctx, config, judge, runio  # noqa: E402
from evaluation.harness import stats as S  # noqa: E402

TASK = "task10_generate"
TYPES = ["summary", "flashcards", "faq", "study_guide"]

_GRADE_SYS = """You grade study material generated from a source document. You are given the
SOURCE text and the GENERATED material.
1. Break the GENERATED material into discrete factual claims about the subject.
2. For each, decide if it is supported by the SOURCE (stated or clearly implied).
3. Rate TOPIC COVERAGE 0.0-1.0: how well the material covers the main topics of the SOURCE.
Respond strict JSON:
{"claims_total": <int>, "claims_supported": <int>, "unsupported_examples": ["..."],
 "coverage": <float 0..1>}"""


def source_text(index_dir, doc_id, limit_words=6000) -> str:
    chunks = json.loads((index_dir / "chunks.json").read_text(encoding="utf-8"))["chunks"]
    parts, total = [], 0
    for _, m in sorted(((int(k), v) for k, v in chunks.items())):
        if m["document_id"] != doc_id:
            continue
        w = m["text"].split()
        if total + len(w) > limit_words:
            break
        parts.append(m["text"])
        total += len(w)
    return "\n".join(parts)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--docs", type=int, default=2, help="How many documents to sample.")
    ap.add_argument("--types", nargs="*", default=TYPES)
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

    from app.services import materials
    from app.services.store import get_record_store

    # Sample content-rich documents deterministically (skip tiny labs).
    docs = sorted(get_record_store().list_documents(), key=lambda d: d["filename"])
    docs = [d for d in docs if "Lecture" in d["filename"]][:args.docs]
    print(f"\n=== TASK 10: GENERATE === docs={len(docs)} types={args.types} dry_run={args.dry_run}")

    run_dir = runio.new_run_dir(TASK)
    runio.write_run_manifest(run_dir, config.RunManifest(task=TASK, started_utc=runio.utc_stamp(),
                                                         extra={"docs": [d["filename"] for d in docs]}))
    if args.dry_run:
        print("  dry-run: generators + grader wired, no API calls.")
        print(f"  would generate {args.types} for: {[d['filename'] for d in docs]}")
        runio.update_results(TASK, {"dry_run": True, "docs": [d["filename"] for d in docs]})
        return

    rows = []
    for d in docs:
        src = source_text(index_dir, d["id"])
        for mtype in args.types:
            gen = materials.generate_material(mtype, [d["id"]])
            verdict = judge.ask(_GRADE_SYS, f"SOURCE:\n{src[:12000]}\n\nGENERATED:\n{gen['content'][:12000]}")
            try:
                j = judge.parse_json(verdict.text)
                total = int(j.get("claims_total", 0) or 0)
                supported = min(int(j.get("claims_supported", 0) or 0), total)
                faith = supported / total if total else None
                cov = float(j.get("coverage", 0.0))
                unsupported = j.get("unsupported_examples", []) or []
            except Exception:
                faith, cov, unsupported, total, supported = None, None, [], 0, 0
            row = {"document": d["filename"], "material_type": mtype,
                   "faithfulness": round(faith, 4) if faith is not None else None,
                   "coverage": round(cov, 4) if cov is not None else None,
                   "hallucinated": bool(unsupported), "unsupported_examples": unsupported,
                   "claims_total": total, "claims_supported": supported}
            rows.append(row)
            runio.save_raw(run_dir, f"material_{d['id']}_{mtype}", gen["content"])
            print(f"  {mtype:11s} {d['filename'][:28]:28s} faith={row['faithfulness']} cov={row['coverage']} halluc={row['hallucinated']}")

    def col(name):
        return [r[name] for r in rows if r[name] is not None]
    summary = {
        "n": len(rows), "underpowered": S.underpowered(len(rows)),
        "faithfulness": S.mean_std(col("faithfulness")),
        "coverage": S.mean_std(col("coverage")),
        "hallucination_rate": S.pct(sum(1 for r in rows if r["hallucinated"]), len(rows)),
        "by_type": {t: {"faithfulness": S.mean_std([r["faithfulness"] for r in rows
                                                    if r["material_type"] == t and r["faithfulness"] is not None]),
                        "coverage": S.mean_std([r["coverage"] for r in rows
                                                if r["material_type"] == t and r["coverage"] is not None])}
                    for t in args.types},
    }
    runio.save_raw(run_dir, "graded", rows)
    runio.save_raw(run_dir, "summary", summary)
    runio.update_results(TASK, summary)
    print(f"  overall faithfulness {summary['faithfulness']}  coverage {summary['coverage']}  "
          f"hallucination {summary['hallucination_rate']['label']}")
    print(f"raw -> {run_dir}")


if __name__ == "__main__":
    main()
