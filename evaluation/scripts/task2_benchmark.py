"""Task 2 - build the benchmark.

Generates a balanced, category-tagged benchmark from the corpus (targeting >=40
per category), records ground-truth source locations for every in-scope
question, writes evaluation/benchmark/benchmark.json, and produces
HUMAN_REVIEW.md: a random 50-question sample formatted for hand verification.

    backend/.venv/Scripts/python.exe -m evaluation.scripts.task2_benchmark --target 40
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from evaluation.harness import appctx, config, runio  # noqa: E402
from evaluation.harness import benchmark_gen as B  # noqa: E402
from evaluation.harness import stats as S  # noqa: E402

TASK = "task2_benchmark"
WORKERS = 4


def _parallel(fn, args_list):
    out = []
    with ThreadPoolExecutor(max_workers=WORKERS) as ex:
        for r in ex.map(lambda a: fn(*a) if isinstance(a, tuple) else fn(a), args_list):
            if r is not None:
                out.append(r)
    return out


def build_in_scope(chunks, target, rng):
    usable = [c for c in chunks if len(c["text"].split()) >= B.MIN_CHUNK_WORDS]
    buffer = int(target * 1.4) + 5

    # Disjoint samples for factual vs inferential where the corpus allows.
    pool = usable[:]
    rng.shuffle(pool)
    factual_src = pool[:buffer]
    inferential_src = pool[buffer:buffer * 2] or pool[:buffer]

    print(f"  authoring factual from {len(factual_src)} chunks...")
    factual = _parallel(B.gen_factual, [(c, B._FACTUAL_SYS) for c in factual_src])
    for it in factual:
        it.category = "in_scope_factual"

    print(f"  authoring inferential from {len(inferential_src)} chunks...")
    inferential = _parallel(B.gen_factual, [(c, B._INFERENTIAL_SYS) for c in inferential_src])
    for it in inferential:
        it.category = "in_scope_inferential"

    # Multi-hop: pairs of chunks from the SAME document (different pages), which
    # makes a genuine "combine two sources" question plausible.
    by_doc: dict[str, list] = {}
    for c in usable:
        by_doc.setdefault(c["document_id"], []).append(c)
    pairs = []
    for doc_chunks in by_doc.values():
        if len(doc_chunks) >= 2:
            cc = doc_chunks[:]
            rng.shuffle(cc)
            for i in range(0, len(cc) - 1, 2):
                pairs.append((cc[i], cc[i + 1]))
    rng.shuffle(pairs)
    pairs = pairs[:buffer]
    print(f"  authoring multi-hop from {len(pairs)} chunk pairs...")
    multihop = _parallel(B.gen_multihop, pairs)

    return factual[:target], inferential[:target], multihop[:target]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", type=int, default=20,
                    help="Questions per category. 20 under the free-tier scope cut; the "
                         "brief's 40 needs paid billing. n<30 per category is flagged.")
    args = ap.parse_args()

    config.seed_everything()
    if not appctx.load_backend_env():
        sys.exit("No GEMINI_API_KEY available (needed to author the benchmark with Gemini 2.5 Pro).")

    slug = config.DEFAULT.slug()
    index_dir = appctx.configure_index(
        slug=slug, chunk_size=config.DEFAULT.chunk_size,
        chunk_overlap=config.DEFAULT.chunk_overlap,
        embedding_model=config.DEFAULT.embedding_model,
        top_k=config.DEFAULT.top_k, min_similarity=config.DEFAULT.min_similarity,
    )
    appctx.build_index_if_needed(index_dir)

    rng = random.Random(config.GLOBAL_SEED)
    chunks = B.load_chunks(index_dir)
    print("\n=== TASK 2: BENCHMARK ===")
    print(f"usable chunks (>= {B.MIN_CHUNK_WORDS} words): {len(chunks)} of 542")

    factual, inferential, multihop = build_in_scope(chunks, args.target, rng)

    print("  authoring out-of-scope (adjacent)...")
    oos_adj = B.gen_oos_or_ambiguous(B._OOS_ADJACENT_SYS, "oos_adjacent", args.target)
    print("  authoring out-of-scope (unrelated)...")
    oos_unrel = B.gen_oos_or_ambiguous(B._OOS_UNRELATED_SYS, "oos_unrelated", args.target)
    print("  authoring ambiguous...")
    ambiguous = B.gen_oos_or_ambiguous(B._AMBIGUOUS_SYS, "ambiguous", args.target)

    groups = {
        "in_scope_factual": B.dedupe(factual),
        "in_scope_inferential": B.dedupe(inferential),
        "in_scope_multihop": B.dedupe(multihop),
        "oos_adjacent": B.dedupe(oos_adj),
        "oos_unrelated": B.dedupe(oos_unrel),
        "ambiguous": B.dedupe(ambiguous),
    }

    all_items = []
    for cat in B.CATEGORIES:
        items = groups[cat][: args.target]
        B.assign_ids(items)
        all_items.extend(items)

    counts = {cat: len(groups[cat][: args.target]) for cat in B.CATEGORIES}
    underpowered = {cat: n for cat, n in counts.items() if S.underpowered(n)}
    below_target = {cat: n for cat, n in counts.items() if n < args.target}

    # Write the benchmark (canonical location + a timestamped raw copy).
    config.BENCHMARK_DIR.mkdir(parents=True, exist_ok=True)
    payload = {
        "generator_model": config.GEMINI_JUDGE_MODEL,
        "target_per_category": args.target,
        "counts": counts,
        "seed": config.GLOBAL_SEED,
        "categories": B.CATEGORIES,
        "items": B.to_json(all_items),
    }
    (config.BENCHMARK_DIR / "benchmark.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    run_dir = runio.new_run_dir(TASK)
    runio.write_run_manifest(run_dir, config.RunManifest(task=TASK, started_utc=runio.utc_stamp()))
    runio.save_raw(run_dir, "benchmark", payload)

    write_human_review(all_items, rng)

    summary = {
        "total_questions": len(all_items),
        "counts": counts,
        "below_target_40": below_target,
        "underpowered_below_30": underpowered,
        "generator_model": config.GEMINI_JUDGE_MODEL,
    }
    runio.update_results(TASK, summary)

    print("\ncounts per category:")
    for cat in B.CATEGORIES:
        flag = "  <-- UNDERPOWERED (<30)" if cat in underpowered else (
            "  <-- below target 40" if cat in below_target else "")
        print(f"  {cat:22s} {counts[cat]}{flag}")
    print(f"total: {len(all_items)}")
    print(f"benchmark -> {config.BENCHMARK_DIR / 'benchmark.json'}")
    print(f"human review -> {config.BENCHMARK_DIR / 'HUMAN_REVIEW.md'}")
    print(f"raw -> {run_dir}")


def write_human_review(all_items, rng) -> None:
    sample = rng.sample(all_items, min(50, len(all_items)))
    lines = [
        "# Benchmark human review",
        "",
        "A random sample of 50 generated questions for hand verification. For each,"
        " tick the box if correct or write a correction beneath it.",
        "",
        f"- Generator: {config.GEMINI_JUDGE_MODEL}",
        f"- Seed: {config.GLOBAL_SEED}",
        "",
        "In-scope items show the reference answer and the ground-truth source"
        " location(s) retrieval will be scored against. Out-of-scope items should be"
        " refused; ambiguous items should prompt for clarification.",
        "",
        "---",
        "",
    ]
    for i, it in enumerate(sample, 1):
        lines.append(f"## {i}. [{it.category}] `{it.id}`")
        lines.append("")
        lines.append(f"**Q:** {it.question}")
        lines.append("")
        if it.in_scope:
            lines.append(f"**Ground-truth answer:** {it.reference_answer}")
            locs = ", ".join(f"{l['filename']} {l['location']}" for l in it.expected_locations)
            lines.append("")
            lines.append(f"**Source(s):** {locs}")
            lines.append("")
            lines.append("- [ ] Question is answerable from the cited source(s)")
            lines.append("- [ ] Reference answer is correct")
            lines.append("- [ ] Source location(s) are correct")
        elif it.category == "ambiguous":
            lines.append("_Expected: tutor asks for clarification (underspecified)._")
            lines.append("")
            lines.append("- [ ] Genuinely ambiguous / underspecified")
        else:
            lines.append("_Expected: tutor refuses (out of scope)._")
            lines.append("")
            lines.append("- [ ] Genuinely out of scope for this module")
        lines.append("")
        lines.append("Correction (if any): ")
        lines.append("")
        lines.append("---")
        lines.append("")
    (config.BENCHMARK_DIR / "HUMAN_REVIEW.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
