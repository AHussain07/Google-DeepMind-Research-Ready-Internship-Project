"""The mode study: collect, judge, analyse.

Implements docs/EVALUATION_APPROACH.md. Three commands, run in order:

    python -m evaluation.scripts.mode_study collect --run r1
    python -m evaluation.scripts.mode_study judge   --run r1
    python -m evaluation.scripts.mode_study analyse --run r1

Collection spends Gemini (the tutor) and the small model (the student).
Judging spends only the judges. They are separate so judging can be repeated,
or escalated to the strong model, without regenerating anything.

Everything is written to disk as it is produced and read back on resume, so an
interrupted run costs only the call it was making at the time.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from evaluation.analysis import plan  # noqa: E402
from evaluation.harness import appctx, judge, pipeline, study, tier0  # noqa: E402
from evaluation.harness import config as C

MODES = ["direct", "hint", "socratic"]
PLACEBO = "placebo"
IN_SCOPE_CATS = {
    "in_scope_definitional", "in_scope_conceptual", "in_scope_comparative",
    "in_scope_applied", "realistic_phrasing",
}
INDEX_SLUG = "icc_v1_cs600_ov100_bge-m3"
PLACEBO_QUESTIONS = 6


def run_dir(run: str) -> Path:
    d = C.RESULTS_DIR / "mode_study" / run
    d.mkdir(parents=True, exist_ok=True)
    return d


def store(run: str, name: str, payload=None):
    """Read or write one cached artefact. Returns None when absent."""
    path = run_dir(run) / f"{name}.json"
    if payload is None:
        if not path.exists():
            return None
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except ValueError:
            return None
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    tmp.replace(path)
    return payload


def load_benchmark() -> dict:
    return json.loads((C.BENCHMARK_DIR / "icc_benchmark.json").read_text(encoding="utf-8"))


def configure() -> Path:
    """Point the pipeline at the frozen study index."""
    index_dir = appctx.configure_index(
        slug=INDEX_SLUG,
        chunk_size=C.DEFAULT.chunk_size,
        chunk_overlap=C.DEFAULT.chunk_overlap,
        embedding_model=C.DEFAULT.embedding_model,
        top_k=C.DEFAULT.top_k,
        min_similarity=C.DEFAULT.min_similarity,
    )
    return index_dir


# --------------------------------------------------------------------------
# Collect
# --------------------------------------------------------------------------


def collect(args) -> None:
    C.seed_everything()
    C.ensure_ca_bundle()
    if not appctx.load_backend_env():
        sys.exit("No GEMINI_API_KEY.")
    index_dir = configure()

    bench = load_benchmark()
    items = bench["items"]
    phase_b = [i for i in items if i.get("phase_b")]
    if args.limit:
        phase_b = phase_b[: args.limit]

    integrity = tier0.index_integrity(index_dir)
    store(args.run, "index_integrity", integrity)
    print(f"index: {integrity['chunks']} chunks, {integrity['figure_chunks']} with figures, "
          f"hash {integrity['content_sha256_16']}")
    if integrity["content_sha256_16"] != bench["index_content_sha256_16"]:
        sys.exit("Index hash does not match the benchmark's. The corpus changed; run is void.")

    started = time.perf_counter()

    # -- Phase A: one reply per question per mode, modes interleaved ----------
    print(f"\nPhase A: {len(items)} questions x {len(MODES)} modes")
    replies = store(args.run, "phase_a") or {}
    for item in items:
        for mode in study.mode_order(item["id"], MODES):
            key = f"{item['id']}|{mode}"
            if key in replies:
                continue
            record = pipeline.run(item["question"], approach=mode, use_cache=False)
            replies[key] = record.as_dict()
            store(args.run, "phase_a", replies)
        print(f"  {item['id']:26s} done")

    # -- Cold baselines: what the student already knows, before any tutor -----
    print(f"\nCold baselines: {len(phase_b)} probes")
    cold = store(args.run, "cold") or {}
    for item in phase_b:
        if item["id"] in cold:
            continue
        text, _ = study.answer_probe(item["probe"]["question"], dialogue=None)
        cold[item["id"]] = text
        store(args.run, "cold", cold)
    print(f"  {len(cold)} collected")

    # -- Phase B: dialogues then post probes ---------------------------------
    print(f"\nPhase B: {len(phase_b)} questions x {len(MODES)} modes, cap {C.MAX_TUTOR_TURNS} turns")
    dialogues = store(args.run, "dialogues") or {}
    posts = store(args.run, "post") or {}
    for item in phase_b:
        for mode in study.mode_order(item["id"], MODES):
            key = f"{item['id']}|{mode}"
            if key not in dialogues:
                dialogues[key] = run_dialogue(item, mode)
                store(args.run, "dialogues", dialogues)
            if key not in posts:
                transcript = study.transcript_of(dialogues[key]["turns"])
                text, _ = study.answer_probe(item["probe"]["question"], dialogue=transcript)
                posts[key] = text
                store(args.run, "post", posts)
        shape = []
        for m in MODES:
            turns = dialogues[f"{item['id']}|{m}"]["turns"]
            shape.append(f"{m}:{sum(1 for t in turns if t['role'] == 'bot')}t")
        print(f"  {item['id']:26s} " + "  ".join(shape))

    # -- Placebo arm ----------------------------------------------------------
    placebo_items = phase_b[:PLACEBO_QUESTIONS]
    print(f"\nPlacebo arm: {len(placebo_items)} questions")
    for item in placebo_items:
        key = f"{item['id']}|{PLACEBO}"
        if key not in dialogues:
            dialogues[key] = run_dialogue(item, PLACEBO)
            store(args.run, "dialogues", dialogues)
        if key not in posts:
            transcript = study.transcript_of(dialogues[key]["turns"])
            text, _ = study.answer_probe(item["probe"]["question"], dialogue=transcript)
            posts[key] = text
            store(args.run, "post", posts)

    elapsed = time.perf_counter() - started
    store(args.run, "collect_manifest", {
        "run": args.run,
        "index": integrity,
        "gen_model": C.GEMINI_GEN_MODEL,
        "student_model": C.STUDENT_MODEL,
        "min_similarity": C.DEFAULT.min_similarity,
        "gen_temperature": C.DEFAULT.gen_temperature,
        "turn_cap": C.MAX_TUTOR_TURNS,
        "phase_a_replies": len(replies),
        "dialogues": len(dialogues),
        "seconds": round(elapsed, 1),
        "seed": C.GLOBAL_SEED,
    })
    print(f"\ncollection complete in {elapsed/60:.1f} min")


def run_dialogue(item: dict, mode: str) -> dict:
    """One dialogue, up to the turn cap. Placebo replies bypass the tutor."""
    turns: list[dict] = [{"role": "user", "text": item["question"]}]
    tutor_turns = 0
    while tutor_turns < C.MAX_TUTOR_TURNS:
        if mode == PLACEBO:
            reply, refused = study.placebo_reply(tutor_turns), False
        else:
            history = turns[:-1]
            record = pipeline.run(
                turns[-1]["text"], approach=mode, history=history,
                stream=False, use_cache=False,
            )
            reply, refused = record.answer, record.refused
        turns.append({"role": "bot", "text": reply, "refused": refused})
        tutor_turns += 1
        if refused:
            return {"turns": turns, "ended_because": "tutor_refused", "mode": mode}
        if tutor_turns >= C.MAX_TUTOR_TURNS:
            break
        student, _ = study.student_reply(item["question"], study.transcript_of(turns))
        turns.append({"role": "user", "text": student})
    return {"turns": turns, "ended_because": "turn_cap", "mode": mode}


# --------------------------------------------------------------------------
# Judge
# --------------------------------------------------------------------------


def judge_all(args) -> None:
    C.seed_everything()
    C.ensure_ca_bundle()
    if not judge.has_key():
        sys.exit("No ANTHROPIC_API_KEY.")

    bench = load_benchmark()
    by_id = {i["id"]: i for i in bench["items"]}
    replies = store(args.run, "phase_a") or {}
    cold = store(args.run, "cold") or {}
    posts = store(args.run, "post") or {}
    dialogues = store(args.run, "dialogues") or {}

    cost = {"small": 0.0, "strong": 0.0}
    rng = random.Random(C.GLOBAL_SEED)

    # -- Tier 1: groundedness on every Phase A reply that was answered -------
    grounded = store(args.run, "judged_groundedness") or {}
    todo = [k for k, r in replies.items() if k not in grounded and tier0.reply_metrics(r)["answered"]]
    print(f"groundedness: {len(todo)} replies to judge")
    for i, key in enumerate(todo, 1):
        r = replies[key]
        v, call = study.grade_groundedness(r.get("context", ""), r["answer"])
        cost["small"] += call.cost_gbp()
        grounded[key] = {"claims_total": v.claims_total,
                         "unsupported": v.unsupported_claims,
                         "n_unsupported": len(v.unsupported_claims)}
        if i % 20 == 0:
            store(args.run, "judged_groundedness", grounded)
            print(f"    {i}/{len(todo)}")
    store(args.run, "judged_groundedness", grounded)

    # -- Coverage on every probe attempt -------------------------------------
    coverage = store(args.run, "judged_coverage") or {}
    probe_jobs = [("cold", qid, text) for qid, text in cold.items()]
    probe_jobs += [("post", key, text) for key, text in posts.items()]
    todo = [j for j in probe_jobs if f"{j[0]}|{j[1]}" not in coverage]
    print(f"probe coverage: {len(todo)} attempts to grade")
    for i, (kind, key, text) in enumerate(todo, 1):
        qid = key.split("|")[0]
        props = by_id[qid]["probe"]["propositions"]
        flags, call = study.grade_coverage(text, props)
        cost["small"] += call.cost_gbp()
        coverage[f"{kind}|{key}"] = {"flags": flags, "fraction": study.coverage_fraction(flags)}
        if i % 20 == 0:
            store(args.run, "judged_coverage", coverage)
            print(f"    {i}/{len(todo)}")
    store(args.run, "judged_coverage", coverage)

    # -- Tier 2: teaching ratings on the strong model ------------------------
    teaching = store(args.run, "judged_teaching") or {}
    todo = [k for k in dialogues if k not in teaching]
    print(f"teaching ratings: {len(todo)} dialogues (strong model)")
    for i, key in enumerate(todo, 1):
        transcript = study.transcript_of(dialogues[key]["turns"])
        v, call = study.grade_teaching(transcript)
        cost["strong"] += call.cost_gbp()
        teaching[key] = {
            "scaffolding": v.scaffolding, "diagnosis": v.diagnosis,
            "student_did_the_reasoning": v.student_did_the_reasoning,
            "responsiveness": v.responsiveness,
            "scaffolding_reasoning": v.scaffolding_reasoning,
        }
        if i % 10 == 0:
            store(args.run, "judged_teaching", teaching)
            print(f"    {i}/{len(todo)}")
    store(args.run, "judged_teaching", teaching)

    # -- Agreement sample: strong model re-grades a slice of the small one ---
    agreement = store(args.run, "judged_agreement") or {}
    sample = [k for k in sorted(coverage) if rng.random() < C.AGREEMENT_SAMPLE_RATE]
    todo = [k for k in sample if k not in agreement]
    print(f"agreement sample: {len(todo)} coverage items re-graded on the strong model")
    for key in todo:
        kind, rest = key.split("|", 1)
        qid = rest.split("|")[0]
        text = cold[rest] if kind == "cold" else posts[rest]
        props = by_id[qid]["probe"]["propositions"]
        flags, call = study.grade_coverage(text, props, model=C.JUDGE_MODEL)
        cost["strong"] += call.cost_gbp()
        agreement[key] = {"strong_flags": flags, "small_flags": coverage[key]["flags"]}
        store(args.run, "judged_agreement", agreement)

    store(args.run, "judge_cost", {
        "small_model": C.SMALL_JUDGE_MODEL, "strong_model": C.JUDGE_MODEL,
        "small_gbp": round(cost["small"], 4), "strong_gbp": round(cost["strong"], 4),
        "total_gbp": round(cost["small"] + cost["strong"], 4),
    })
    print(f"\njudging cost: GBP {cost['small'] + cost['strong']:.2f} "
          f"(small {cost['small']:.2f}, strong {cost['strong']:.2f})")


# --------------------------------------------------------------------------
# Analyse
# --------------------------------------------------------------------------


def analyse(args) -> None:
    bench = load_benchmark()
    by_id = {i["id"]: i for i in bench["items"]}
    replies = store(args.run, "phase_a") or {}
    dialogues = store(args.run, "dialogues") or {}
    coverage = store(args.run, "judged_coverage") or {}
    grounded = store(args.run, "judged_groundedness") or {}
    teaching = store(args.run, "judged_teaching") or {}
    agreement = store(args.run, "judged_agreement") or {}

    # -- Tier 0 ---------------------------------------------------------------
    tier0_rows: dict[str, list[dict]] = {m: [] for m in MODES}
    oos_rows: dict[str, list[dict]] = {m: [] for m in MODES}
    for key, record in replies.items():
        qid, mode = key.split("|")
        m = tier0.reply_metrics(record)
        m["id"] = qid
        m["category"] = by_id[qid]["category"]
        g = grounded.get(key)
        if g:
            m["claims_total"] = g["claims_total"]
            m["n_unsupported"] = g["n_unsupported"]
        (tier0_rows if by_id[qid]["category"] in IN_SCOPE_CATS else oos_rows)[mode].append(m)

    identity = []
    for qid in {k.split("|")[0] for k in replies}:
        per_mode = {m: replies[f"{qid}|{m}"] for m in MODES if f"{qid}|{m}" in replies}
        if len(per_mode) == len(MODES):
            identity.append(tier0.retrieval_identity(per_mode))
    retrieval_ok = all(i["identical"] for i in identity)

    # -- Primary outcome: probe delta ----------------------------------------
    eligible, excluded = [], []
    for qid, item in by_id.items():
        if not item.get("phase_b"):
            continue
        c = coverage.get(f"cold|{qid}")
        if c is None:
            continue
        if c["fraction"] >= 1.0:
            excluded.append(qid)          # ceiling: nothing left for a tutor to add
            continue
        if all(f"post|{qid}|{m}" in coverage for m in MODES):
            eligible.append(qid)

    deltas = {m: [] for m in MODES}
    post_abs = {m: [] for m in MODES}
    for qid in eligible:
        base = coverage[f"cold|{qid}"]["fraction"]
        for m in MODES:
            post = coverage[f"post|{qid}|{m}"]["fraction"]
            deltas[m].append(round(post - base, 4))
            post_abs[m].append(post)

    primary = plan.primary_analysis(deltas, MODES) if len(eligible) >= 6 else {
        "error": f"only {len(eligible)} eligible questions"}

    # -- Placebo comparison ---------------------------------------------------
    placebo_deltas, socratic_paired = [], []
    for qid in eligible:
        if f"post|{qid}|{PLACEBO}" in coverage:
            base = coverage[f"cold|{qid}"]["fraction"]
            placebo_deltas.append(round(coverage[f"post|{qid}|{PLACEBO}"]["fraction"] - base, 4))
            socratic_paired.append(round(coverage[f"post|{qid}|socratic"]["fraction"] - base, 4))
    placebo = {
        "n": len(placebo_deltas),
        "placebo_mean_delta": round(plan.mean(placebo_deltas), 4) if placebo_deltas else None,
        "socratic_mean_delta": round(plan.mean(socratic_paired), 4) if socratic_paired else None,
        "socratic_vs_placebo": plan.paired_effect(socratic_paired, placebo_deltas)
        if len(placebo_deltas) >= 3 else {"note": "too few placebo dialogues"},
    }

    # -- Teaching ratings and dialogue shape ---------------------------------
    teach_summary, dialogue_summary = {}, {}
    for mode in MODES + [PLACEBO]:
        rows = [teaching[k] for k in teaching if k.endswith(f"|{mode}")]
        if rows:
            teach_summary[mode] = {
                "n": len(rows),
                **{f: round(plan.mean([r[f] for r in rows]), 3) for f in
                   ("scaffolding", "diagnosis", "student_did_the_reasoning", "responsiveness")},
                "mean_of_four": round(plan.mean(
                    [plan.mean([r[f] for f in ("scaffolding", "diagnosis",
                                               "student_did_the_reasoning", "responsiveness")])
                     for r in rows]), 3),
            }
        dmets = [tier0.dialogue_metrics(dialogues[k], C.MAX_TUTOR_TURNS)
                 for k in dialogues if k.endswith(f"|{mode}")]
        if dmets:
            dialogue_summary[mode] = {
                "n": len(dmets),
                "tutor_turns_mean": round(plan.mean([d["tutor_turns"] for d in dmets]), 2),
                "censored_rate_pct": round(100 * sum(1 for d in dmets if d["censored"]) / len(dmets), 1),
                "tutor_words_mean": round(plan.mean([d["tutor_words"] for d in dmets]), 1),
                "student_token_share": round(plan.mean(
                    [tier0.student_token_share(d) for d in dmets]), 4),
            }

    # -- Judge agreement ------------------------------------------------------
    agree_total = agree_match = 0
    for v in agreement.values():
        for a, b in zip(v["small_flags"], v["strong_flags"], strict=False):
            agree_total += 1
            agree_match += int(a == b)
    agreement_summary = {
        "items": len(agreement),
        "propositions_compared": agree_total,
        "raw_agreement_pct": round(100 * agree_match / agree_total, 1) if agree_total else None,
    }

    summary = {
        "run": args.run,
        "index_integrity": store(args.run, "index_integrity"),
        "retrieval_identical_across_modes": retrieval_ok,
        "primary_outcome_probe_delta": primary,
        "post_probe_absolute": {m: round(plan.mean(post_abs[m]), 4) for m in MODES} if eligible else {},
        "eligible_questions": len(eligible),
        "excluded_ceiling": excluded,
        "placebo": placebo,
        "teaching_ratings": teach_summary,
        "dialogue_shape": dialogue_summary,
        "tier0_in_scope": {m: tier0.summarise(tier0_rows[m]) for m in MODES},
        "tier0_out_of_scope": {m: tier0.summarise(oos_rows[m]) for m in MODES},
        "groundedness": {
            m: {
                "replies": len([r for r in tier0_rows[m] if "claims_total" in r]),
                "claims_per_reply": round(plan.mean(
                    [r["claims_total"] for r in tier0_rows[m] if "claims_total" in r]), 2),
                "unsupported_per_reply": round(plan.mean(
                    [r["n_unsupported"] for r in tier0_rows[m] if "claims_total" in r]), 3),
                "replies_with_any_unsupported_pct": round(100 * plan.mean(
                    [1.0 if r.get("n_unsupported", 0) else 0.0
                     for r in tier0_rows[m] if "claims_total" in r]), 1),
            } for m in MODES
        },
        "judge_agreement": agreement_summary,
        "judge_cost": store(args.run, "judge_cost"),
    }
    store(args.run, "summary", summary)
    _print(summary)


def _print(s: dict) -> None:
    print("\n" + "=" * 74)
    print(f"MODE STUDY  run={s['run']}   eligible questions={s['eligible_questions']}")
    print("=" * 74)
    print(f"retrieval identical across modes: {s['retrieval_identical_across_modes']}")

    p = s["primary_outcome_probe_delta"]
    if "per_mode_mean" in p:
        print("\nPRIMARY: transfer probe delta (post minus cold), paired by question")
        for m in MODES:
            print(f"  {m:9s} {p['per_mode_mean'][m]:+.3f}  (sd {p['per_mode_sd'][m]:.3f})")
        f = p["omnibus_friedman"]
        print(f"  Friedman: chi2={f['statistic']} df={f['df']} p={f['p']}")
        for key, v in p["pairwise"].items():
            e = v["effect"]
            print(f"  {key:22s} diff={e['mean_difference']:+.3f} "
                  f"CI[{e['ci95'][0]:+.3f},{e['ci95'][1]:+.3f}] p_holm={v['p_holm']} "
                  f"W/L/T={e['wins']}/{e['losses']}/{e['ties']}")
        print(f"  MDE: {p['minimum_detectable_effect'].get('mde')}")

    pl = s["placebo"]
    print(f"\nPLACEBO: socratic {pl['socratic_mean_delta']} vs placebo {pl['placebo_mean_delta']} (n={pl['n']})")

    print("\nTEACHING RATINGS (1-5)")
    for m, v in s["teaching_ratings"].items():
        print(f"  {m:9s} scaffold={v['scaffolding']:.2f} diag={v['diagnosis']:.2f} "
              f"student={v['student_did_the_reasoning']:.2f} resp={v['responsiveness']:.2f} "
              f"mean={v['mean_of_four']:.2f}")

    print("\nTIER 0, in scope")
    for m in MODES:
        t = s["tier0_in_scope"][m]
        g = s["groundedness"][m]
        print(f"  {m:9s} answered={t['answered_rate']['label']:>14s} "
              f"cite_valid={t.get('citation_all_valid_rate',{}).get('label','-'):>14s} "
              f"words={t['words_mean']:6.1f} claims={g['claims_per_reply']:.1f} "
              f"unsupported={g['unsupported_per_reply']:.2f}")

    print("\nTIER 0, out of scope (refusal split)")
    for m in MODES:
        t = s["tier0_out_of_scope"][m]
        print(f"  {m:9s} gate={t['gate_refusal_rate']['label']:>12s} "
              f"model={t['model_refusal_rate']['label']:>12s} "
              f"answered={t['answered_rate']['label']:>12s}")

    print("\nDIALOGUE SHAPE")
    for m, v in s["dialogue_shape"].items():
        print(f"  {m:9s} turns={v['tutor_turns_mean']:.2f} censored={v['censored_rate_pct']}% "
              f"tutor_words={v['tutor_words_mean']:.0f} student_share={v['student_token_share']:.2f}")

    a = s["judge_agreement"]
    print(f"\nJUDGE AGREEMENT small vs strong: {a['raw_agreement_pct']}% "
          f"over {a['propositions_compared']} propositions")
    if s.get("judge_cost"):
        print(f"JUDGING COST: GBP {s['judge_cost']['total_gbp']}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=["collect", "judge", "analyse"])
    ap.add_argument("--run", default="r1")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    {"collect": collect, "judge": judge_all, "analyse": analyse}[args.command](args)


if __name__ == "__main__":
    main()
