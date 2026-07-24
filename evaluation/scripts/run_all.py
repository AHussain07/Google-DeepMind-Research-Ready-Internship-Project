"""One-command orchestrator for the whole suite.

Runs the tasks in dependency order as isolated subprocesses (a failure in one
does not abort the rest). Each task writes its own timestamped raw output and
merges into results/results.json, so the run is resumable by re-invoking.

Defaults are free-tier-safe: the small hand-authored validation benchmark and
low per-task limits. For the real run, enable billing and pass --paid, which
lifts the rate limiter and switches to the full generated benchmark.

    # free-tier smoke of the whole pipeline (tiny, cheap)
    backend/.venv/Scripts/python.exe -m evaluation.scripts.run_all

    # full run once billing is enabled
    backend/.venv/Scripts/python.exe -m evaluation.scripts.run_all --paid --reps 3
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
PY = sys.executable


def run(mod: str, *cargs: str) -> int:
    cmd = [PY, "-m", mod, *cargs]
    print(f"\n>>> {' '.join(cmd)}")
    return subprocess.run(cmd, cwd=str(_REPO_ROOT)).returncode


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--paid", action="store_true",
                    help="Billing enabled: lift the rate limiter and use the full generated benchmark.")
    ap.add_argument("--benchmark", default=None, help="Override benchmark file.")
    ap.add_argument("--limit", type=int, default=4, help="Per-task question cap for LLM tasks (free-tier).")
    ap.add_argument("--reps", type=int, default=1)
    ap.add_argument("--target", type=int, default=40, help="Benchmark size per category (--paid only).")
    ap.add_argument("--skip-llm", action="store_true", help="Only the LLM-free tasks (1, 3, 5, 9).")
    args = ap.parse_args()

    if args.paid:
        os.environ.setdefault("EVAL_MAX_RPM", "600")
        bench = args.benchmark or "benchmark.json"
        limit_args = []  # no cap
    else:
        bench = args.benchmark or "validation_benchmark.json"
        limit_args = ["--limit", str(args.limit)]

    S = "scripts"
    # 1. corpus (LLM-free)
    run(f"evaluation.{S}.task1_corpus")

    # 2. benchmark (only build the generated one on paid quota)
    if args.paid and (args.benchmark in (None, "benchmark.json")):
        run(f"evaluation.{S}.task2_benchmark", "--target", str(args.target))
    else:
        print("\n>>> Task 2 (benchmark authoring) skipped on free tier; using", bench)

    # 3, 5, 9: LLM-free (retrieval / scope-gate / retrieval ablations)
    run(f"evaluation.{S}.task3_retrieval", "--benchmark", bench)
    run(f"evaluation.{S}.task5_scope", "--benchmark", bench)
    run(f"evaluation.{S}.task9_ablations", "--benchmark", bench)

    # 6: latency/cost (a few LLM calls)
    if not args.skip_llm:
        run(f"evaluation.{S}.task6_latency", "--warm-n", "20", *(["--run-concurrency"] if args.paid else []))

    if args.skip_llm:
        print("\n--skip-llm: stopping after the LLM-free tasks.")
        return

    # 4, 7, 8, 10: LLM-graded (need quota)
    run(f"evaluation.{S}.task4_answer_quality", "--benchmark", bench, "--repeats", str(args.reps), *limit_args)
    run(f"evaluation.{S}.task5_scope", "--benchmark", bench)  # re-run for confidence calibration (needs Task 4)
    run(f"evaluation.{S}.task7_modes", "--benchmark", bench, *limit_args,
        *(["--persona-questions", "3"] if args.paid else ["--persona-questions", "1"]))
    run(f"evaluation.{S}.task8_baseline", "--benchmark", bench, *limit_args)
    run(f"evaluation.{S}.task10_generate", *(["--docs", "4"] if args.paid else ["--docs", "1"]))

    print("\nAll tasks attempted. See evaluation/results/results.json and REPORT.md.")


if __name__ == "__main__":
    main()
