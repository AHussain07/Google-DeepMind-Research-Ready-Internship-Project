"""Task 6 - latency and cost, instrumented stage by stage.

Reports, per stage and end to end: p50/p90/p95/p99 latency, cold vs warm,
time-to-first-token, input/output tokens (mean and p95), cost per query in GBP,
and a projection for 100 students asking 20 questions a week. Then a concurrency
test at 1/5/10/25 simultaneous users showing how latency degrades.

Hardware/network are recorded in the manifest. The dominant cost is the two
Gemini calls per answered query (generation + faithfulness); embedding and
retrieval are local.

Smoke defaults are modest; pass --warm-n / --concurrency to scale up for the
full 3-repeat run.

    backend/.venv/Scripts/python.exe -m evaluation.scripts.task6_latency --warm-n 20
"""

from __future__ import annotations

import argparse
import platform
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from evaluation.harness import appctx, config, pipeline, runio  # noqa: E402
from evaluation.harness import stats as S  # noqa: E402
from evaluation.harness.probes import LATENCY_PROBES  # noqa: E402

TASK = "task6_latency"


def hardware_manifest() -> dict:
    info = {
        "platform": platform.platform(),
        "processor": platform.processor(),
        "python": platform.python_version(),
        "gpu": "none (CPU embedding)",
        "network": "residential broadband; Gemini API over the public internet",
    }
    try:
        import psutil  # optional

        info["logical_cpus"] = psutil.cpu_count()
        info["ram_gb"] = round(psutil.virtual_memory().total / 1e9, 1)
    except Exception:
        import os

        info["logical_cpus"] = os.cpu_count()
    return info


def stage_percentiles(records: list[pipeline.PipelineRecord]) -> dict:
    def col(attr):
        return [getattr(r.timings, attr) for r in records if getattr(r.timings, attr) is not None]

    out = {}
    for stage in ["embed_s", "retrieve_s", "prompt_s", "generate_s", "post_s", "end_to_end_s"]:
        vals = col(stage)
        out[stage] = {**S.percentiles(vals), "mean": round(S.mean(vals), 4), "n": len(vals)}
    ttfts = [r.timings.ttft_s for r in records if r.timings.ttft_s is not None]
    out["ttft_s"] = {**S.percentiles(ttfts), "mean": round(S.mean(ttfts), 4), "n": len(ttfts)}
    return out


def token_and_cost(records: list[pipeline.PipelineRecord]) -> dict:
    answered = [r for r in records if not r.refused]
    in_toks = [r.total_input_tokens() for r in answered]
    out_toks = [r.total_output_tokens() for r in answered]
    costs = [r.cost_gbp() for r in answered]
    return {
        "answered_n": len(answered),
        "input_tokens": {"mean": round(S.mean(in_toks), 1), **S.percentiles(in_toks, (95,))},
        "output_tokens": {"mean": round(S.mean(out_toks), 1), **S.percentiles(out_toks, (95,))},
        "cost_gbp_per_query": {"mean": round(S.mean(costs), 8),
                               "p95": S.percentiles(costs, (95,))["p95"]},
    }


def projection(mean_cost_gbp: float) -> dict:
    per_week = config.PROJECTION_STUDENTS * config.PROJECTION_QUESTIONS_PER_WEEK
    per_day_peak = per_week / 5  # spread over a 5-day teaching week
    return {
        "tier_now": "free",
        "real_cost_gbp_today": 0.0,  # the key runs on the free tier; nothing is billed
        "real_cost_note": "The system currently runs on the Gemini free tier, so actual "
                          "spend is GBP 0. The figures below are what it WOULD cost at paid "
                          "list pricing; they are estimates, not money spent.",
        "assumptions": {
            "students": config.PROJECTION_STUDENTS,
            "questions_per_student_per_week": config.PROJECTION_QUESTIONS_PER_WEEK,
            "weeks": config.PROJECTION_WEEKS,
            "mean_cost_gbp_per_query": round(mean_cost_gbp, 8),
            "api_calls_per_answered_query": 2,  # generation + faithfulness
        },
        "queries_per_week": per_week,
        "cost_gbp_per_week_paid": round(per_week * mean_cost_gbp, 4),
        "cost_gbp_per_semester_paid": round(per_week * config.PROJECTION_WEEKS * mean_cost_gbp, 2),
        "free_tier_feasible": False,
        "free_tier_note": (
            f"The target load is {per_week} queries/week (~{per_day_peak:.0f}/day), each making "
            f"2 API calls. The free tier is 5 requests/minute plus a low daily cap, so it "
            f"CANNOT serve this load: a paid tier is required to run at scale."
        ),
    }


def warm_run(warm_n: int, run_dir: Path) -> tuple[dict, dict, dict, list]:
    """First query is cold (model load + first connection); the rest are warm."""
    records: list[pipeline.PipelineRecord] = []
    cold = None
    i = 0
    while len(records) < warm_n:
        q = LATENCY_PROBES[i % len(LATENCY_PROBES)]
        # use_cache=False: this task measures how long a real call takes, and a
        # cached record would return last week's timings instantly.
        rec = pipeline.run(q, approach="direct", score_faithfulness=True,
                           stream=True, use_cache=False)
        if i == 0:
            cold = rec  # first query: includes BGE-M3 load, not a warm sample
        else:
            records.append(rec)
        i += 1

    runio.save_raw(run_dir, "warm_records", [r.as_dict() for r in records])
    runio.save_raw(run_dir, "cold_record", cold.as_dict())
    return (
        {"cold_end_to_end_s": round(cold.timings.end_to_end_s, 3),
         "cold_embed_s_incl_model_load": round(cold.timings.embed_s, 3),
         "note": "Cold = first query in a fresh process; embed includes BGE-M3 load."},
        stage_percentiles(records),
        token_and_cost(records),
        records,
    )


def concurrency_test(levels: list[int], run_dir: Path) -> dict:
    """Fire N simultaneous pipeline runs and measure latency degradation."""
    results = {}
    probes = LATENCY_PROBES
    for level in levels:
        n_requests = max(level, 20)
        tasks = [probes[i % len(probes)] for i in range(n_requests)]
        latencies: list[float] = []
        errors = 0

        def one(q):
            t = time.perf_counter()
            try:
                pipeline.run(q, approach="direct", score_faithfulness=True, stream=False, use_cache=False)
                return time.perf_counter() - t, None
            except Exception as e:  # rate limits etc. are part of the finding
                return time.perf_counter() - t, str(e)[:200]

        wall = time.perf_counter()
        with ThreadPoolExecutor(max_workers=level) as ex:
            for lat, err in ex.map(one, tasks):
                latencies.append(lat)
                if err:
                    errors += 1
        wall = time.perf_counter() - wall

        results[str(level)] = {
            "concurrent_users": level,
            "requests": n_requests,
            "errors": errors,
            "wall_s": round(wall, 3),
            "throughput_qps": round(n_requests / wall, 3) if wall else None,
            "latency_s": {**S.percentiles(latencies), "mean": round(S.mean(latencies), 3),
                          "n": len(latencies)},
        }
        print(f"  concurrency {level:2d}: p50={results[str(level)]['latency_s']['p50']}s "
              f"p95={results[str(level)]['latency_s']['p95']}s "
              f"throughput={results[str(level)]['throughput_qps']}qps errors={errors}")
    runio.save_raw(run_dir, "concurrency", results)
    return results


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--warm-n", type=int, default=20)
    ap.add_argument("--concurrency", type=int, nargs="*", default=[1, 5, 10, 25])
    ap.add_argument("--skip-concurrency", action="store_true")
    ap.add_argument("--run-concurrency", action="store_true",
                    help="Force the concurrency test. Only meaningful with paid billing "
                         "(EVAL_MAX_RPM high); on the free tier it just measures 429 backoff.")
    args = ap.parse_args()

    config.seed_everything()
    if not appctx.load_backend_env():
        sys.exit("No GEMINI_API_KEY available.")

    slug = config.DEFAULT.slug()
    index_dir = appctx.configure_index(
        slug=slug, chunk_size=config.DEFAULT.chunk_size,
        chunk_overlap=config.DEFAULT.chunk_overlap,
        embedding_model=config.DEFAULT.embedding_model,
        top_k=config.DEFAULT.top_k, min_similarity=config.DEFAULT.min_similarity,
    )
    appctx.build_index_if_needed(index_dir)

    run_dir = runio.new_run_dir(TASK)
    hw = hardware_manifest()
    manifest = config.RunManifest(task=TASK, started_utc=runio.utc_stamp(), extra={"hardware": hw})
    runio.write_run_manifest(run_dir, manifest)

    print("\n=== TASK 6: LATENCY & COST ===")
    print(f"hardware: {hw.get('logical_cpus')} CPUs, {hw.get('ram_gb', '?')} GB RAM, GPU none")
    print(f"warming up and timing {args.warm_n} warm queries (+1 cold)...")
    cold, stages, tokcost, _records = warm_run(args.warm_n, run_dir)

    print(f"  cold end-to-end: {cold['cold_end_to_end_s']}s "
          f"(embed incl. model load {cold['cold_embed_s_incl_model_load']}s)")
    for stage, v in stages.items():
        print(f"  {stage:14s} p50={v['p50']} p90={v['p90']} p95={v['p95']} mean={v['mean']} (n={v['n']})")
    print(f"  tokens in: mean={tokcost['input_tokens']['mean']} out: mean={tokcost['output_tokens']['mean']}")
    print(f"  cost/query: GBP {tokcost['cost_gbp_per_query']['mean']:.6f}")

    proj = projection(tokcost["cost_gbp_per_query"]["mean"])
    print("  real cost today: GBP 0.00 (free tier)")
    print(f"  paid projection: GBP {proj['cost_gbp_per_week_paid']}/week, "
          f"GBP {proj['cost_gbp_per_semester_paid']}/semester ({config.PROJECTION_WEEKS} weeks)")

    # Concurrency is only interpretable on a paid tier. On the free tier (5 RPM)
    # it measures rate-limit backoff, not real degradation, so it is skipped and
    # the reason is recorded rather than producing a misleading number.
    rpm = int(__import__("os").environ.get("EVAL_MAX_RPM", "5"))
    if args.run_concurrency and rpm >= 60:
        print("concurrency test:")
        conc = concurrency_test(args.concurrency, run_dir)
    else:
        conc = {
            "measured": False,
            "reason": (
                f"Not measurable on the free tier: EVAL_MAX_RPM={rpm}. With a 5 requests/minute "
                f"ceiling, a 1/5/10/25-user concurrency test measures 429 backoff, not genuine "
                f"latency degradation. Enable paid billing, set EVAL_MAX_RPM high, and re-run "
                f"with --run-concurrency to measure this properly."
            ),
            "levels_requested": args.concurrency,
        }
        print(f"concurrency: SKIPPED - {conc['reason']}")

    summary = {
        "hardware": hw,
        "warm_n": args.warm_n,
        "cold": cold,
        "stage_latency": stages,
        "tokens_and_cost": tokcost,
        "projection": proj,
        "concurrency": conc,
        "underpowered_flags": {
            "p99": args.warm_n < 100,  # p99 needs ~100+ samples
        },
    }
    runio.save_raw(run_dir, "summary", summary)
    runio.update_results(TASK, summary)
    print(f"\nraw -> {run_dir}")
    if args.warm_n < 100:
        print("NOTE: p99 latency is underpowered at this sample size; flagged in results.")


if __name__ == "__main__":
    main()
