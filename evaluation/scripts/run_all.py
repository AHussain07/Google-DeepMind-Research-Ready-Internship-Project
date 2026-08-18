"""One command for the whole suite, in dependency order.

Each task runs as its own subprocess, so a failure in one does not abort the
rest, and each writes its own timestamped raw output and merges into
results/results.json. Re-invoking is always safe: the LLM-free tasks recompute
in seconds and the LLM tasks read their cached answers.

The free tier shapes the order. The LLM-free tasks (corpus, retrieval, scope)
cost nothing and run in full every time. The mode study spends the day's ~20
Gemini calls collecting answers, then stops; running this again tomorrow picks
up where it left off. Judging is a separate step because it runs on Anthropic
and is not bound by the Gemini quota, so it is worth doing once collection is
finished rather than a slice at a time.

    # everything that is free, plus today's slice of the mode study
    backend/.venv/Scripts/python.exe -m evaluation.scripts.run_all

    # how much of the study is collected
    backend/.venv/Scripts/python.exe -m evaluation.scripts.task7_modes status

    # once collection is complete: grade it and write the summary
    backend/.venv/Scripts/python.exe -m evaluation.scripts.run_all --judge-only

    # with a paid Gemini key: no daily cap, no rate limiter
    backend/.venv/Scripts/python.exe -m evaluation.scripts.run_all --paid
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
PY = sys.executable
S = "evaluation.scripts"


def run(mod: str, *cargs: str) -> int:
    cmd = [PY, "-m", mod, *cargs]
    print(f"\n>>> {' '.join(cmd)}")
    return subprocess.run(cmd, cwd=str(_REPO_ROOT)).returncode


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--paid", action="store_true",
                    help="Billing enabled: lift the rate limiter and the daily cap.")
    ap.add_argument("--benchmark", default="validation_benchmark.json")
    ap.add_argument("--limit", type=int, default=0, help="Cap in-scope questions (0 = all).")
    ap.add_argument("--dialogue-questions", type=int, default=6)
    ap.add_argument("--skip-llm", action="store_true",
                    help="Only the tasks that make no API calls at all.")
    ap.add_argument("--judge-only", action="store_true",
                    help="Skip collection; grade what is already cached.")
    args = ap.parse_args()

    paid_args = ["--unmetered"] if args.paid else []
    if args.paid:
        os.environ.setdefault("EVAL_MAX_RPM", "600")

    limit_args = ["--limit", str(args.limit)] if args.limit else []
    bench_args = ["--benchmark", args.benchmark]

    if not args.judge_only:
        # --- LLM-free. Local embeddings and FAISS only, so these are free and
        # run in full on every invocation. -------------------------------------
        run(f"{S}.task1_corpus")
        run(f"{S}.task3_retrieval", *bench_args)
        # Re-derives min_similarity for the indexed corpus rather than assuming
        # the shipped value transfers from the deck it was tuned on. Everything
        # downstream inherits its refusal behaviour, so it goes first.
        run(f"{S}.task5_scope", *bench_args)

        if args.skip_llm:
            print("\n--skip-llm: stopping after the tasks that make no API calls.")
            return

        # --- Latency and cost. A handful of real calls, deliberately uncached.
        run(f"{S}.task6_latency", "--warm-n", "5" if not args.paid else "20")

        # --- The mode study. Spends whatever Gemini quota is left, in order:
        # single-turn answers first, because Phase 2's dialogues are only worth
        # collecting once Phase 1 shows the modes behave as intended.
        run(f"{S}.task7_modes", "collect", "--phase", "1", *bench_args, *limit_args, *paid_args)
        run(f"{S}.task7_modes", "collect", "--phase", "2", *bench_args, *limit_args,
            "--dialogue-questions", str(args.dialogue_questions), *paid_args)

    # --- Judging. Anthropic only: not bound by the Gemini daily cap, so it can
    # grade everything collected so far in one pass.
    run(f"{S}.task7_modes", "judge", *bench_args, *limit_args,
        "--dialogue-questions", str(args.dialogue_questions))

    run(f"{S}.task7_modes", "status", *bench_args, *limit_args,
        "--dialogue-questions", str(args.dialogue_questions))
    print("\nSee evaluation/results/results.json and evaluation/results/REPORT.md.")


if __name__ == "__main__":
    main()
