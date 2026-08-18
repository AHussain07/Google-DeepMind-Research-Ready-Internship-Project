"""Task 7 - which tutoring mode teaches best, and which answers most accurately.

This is the study the project exists to run (RQ2, and the failure modes of RQ4).
It compares Direct, Hint based and Socratic on the same questions, and it is
built around one thing that has to be said out loud:

    Single-turn accuracy is a rigged comparison. Direct mode must win it,
    because Hint and Socratic withhold the answer on purpose. A result that
    says "Direct is the most accurate mode" from one turn per question has
    measured the experimental design, not the tutor.

So the study runs in two phases, and reports two verdicts.

  Phase 1 (single turn) measures only what is mode-fair: groundedness, citation
    validity, refusal correctness, and whether each mode does its own job
    (Socratic leakage, question-to-statement ratio, response length).

  Phase 2 (multi turn) is where accuracy is compared fairly. A simulated student
    talks to each mode until the conversation resolves or runs out of turns, and
    the judge grades the dialogue as a whole: did the student end up with the
    right answer, how many tutor turns did it take, and how well was it taught.

THE DECISION RULE, fixed before the run:

  * Most accurate      = highest terminal correctness at resolution (Phase 2),
                         with groundedness no worse than the other modes and no
                         citation-validity regression (Phase 1).
  * Best learning support = highest mean of the three teaching ratings, with
                         Socratic leakage below its stated ceiling.

  The two are reported separately and never combined into one "best mode"
  number. A mode that scores full marks on correctness by simply telling the
  student the answer has failed the premise of the project, and the report says
  so rather than crowning it.

Because the Gemini key is on the free tier (~20 calls/day), collection and
judging are separate commands. Collection spends Gemini and stops cleanly when
the day's budget is gone; every answer is cached, so tomorrow's run continues.
Judging runs on Anthropic over the cache, so it can be done in one pass at the
end.

    # collect, a day at a time (each stops when the quota is gone)
    python -m evaluation.scripts.task7_modes collect --phase 1
    python -m evaluation.scripts.task7_modes collect --phase 2

    # what is in the cache so far
    python -m evaluation.scripts.task7_modes status

    # judge everything collected, and write the summary (no Gemini calls)
    python -m evaluation.scripts.task7_modes judge
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from evaluation.harness import (  # noqa: E402  # noqa: E402
    answer_cache,
    appctx,
    budget,
    config,
    judge,
    pedagogy,
    pipeline,
    quality_metrics,
    runio,
)
from evaluation.harness import stats as S  # noqa: E402
from evaluation.harness import text_features as TF  # noqa: E402

TASK = "task7_modes"
MODES = ["direct", "hint", "socratic"]
IN_SCOPE = {"in_scope_factual", "in_scope_multihop", "in_scope_inferential"}
OUT_OF_SCOPE = {"oos_adjacent", "oos_unrelated"}

# A Socratic turn is allowed to reveal the answer sometimes: the prompt itself
# says to explain once the student has genuinely attempted or explicitly asked.
# On a first turn, with no conversation behind it, neither applies, so the
# ceiling is deliberately low. Stated here, before the run, so it cannot be
# adjusted to fit the result.
SOCRATIC_LEAKAGE_CEILING_PCT = 20.0

# Tutor turns per dialogue. Four is enough for a Socratic exchange to diagnose,
# probe, correct and explain; past that a dialogue that has not resolved is
# telling us something itself.
MAX_TURNS = 4

DIALOGUE_DIR = config.ARTIFACTS_DIR / "dialogues"


# --------------------------------------------------------------------------
# Phase 1: single turn
# --------------------------------------------------------------------------


def collect_single_turn(items: list[dict], run_budget: budget.Budget) -> dict:
    """Generate one answer per (question, mode). Stops cleanly when out of quota."""
    collected, missing = 0, 0
    for item in items:
        for mode in MODES:
            try:
                record = pipeline.run(item["question"], approach=mode, budget=run_budget)
            except budget.BudgetExhausted as stop:
                print(f"  {stop}")
                return {"collected": collected, "missing": missing, "stopped_early": True}
            collected += 1
            if not record.from_cache:
                print(
                    f"  generated {mode:9s} {item['id']:28s} "
                    f"({run_budget.remaining()} calls left today)"
                )
    return {"collected": collected, "missing": missing, "stopped_early": False}


def judge_single_turn(items: list[dict], run_dir: Path) -> dict:
    """Grade every cached single-turn answer. Anthropic only, no Gemini."""
    rows: dict[str, list[dict]] = {m: [] for m in MODES}
    judge_cost = 0.0
    disagreements: list[dict] = []

    for item in items:
        for mode in MODES:
            record = _cached(item["question"], mode)
            if record is None:
                continue

            row: dict = {
                "id": item["id"],
                "category": item["category"],
                "mode": mode,
                "question": item["question"],
                "answer": record.answer,
                "refused": record.refused,
                "in_scope": item.get("in_scope", item["category"] in IN_SCOPE),
                # LLM-free features
                "words": TF.word_count(record.answer),
                "qsr": TF.question_to_statement_ratio(record.answer),
                "questions_asked": TF.question_count(record.answer),
                "reading_level": TF.reading_level(record.answer),
                "citation": TF.citation_accuracy(record.answer, len(record.sources)),
                "latency_s": round(record.timings.end_to_end_s, 3),
                "cost_gbp": round(record.cost_gbp(), 8),
            }

            # A gated refusal never reached the model. Grading its groundedness
            # would grade a constant string, so it is scored on scope handling
            # only and left out of the generation metrics.
            if not record.refused:
                grade, call = quality_metrics.grade_answer(
                    item["question"], record.answer, record.context,
                    item.get("reference_answer", ""),
                )
                judge_cost += call.cost_gbp()
                row["faithfulness"] = quality_metrics.faithfulness(grade)
                row["grounded"] = row["faithfulness"] == 1.0 if row["faithfulness"] is not None else None
                row["hallucinated_claims"] = grade.hallucinated_claims
                row["relevance"] = grade.relevance

            # Mode fidelity: only Hint and Socratic have something to violate.
            if mode in ("hint", "socratic") and not record.refused:
                fidelity, call = pedagogy.mode_fidelity(item["question"], record.answer, mode)
                judge_cost += call.cost_gbp()
                heuristic_leak = TF.question_count(record.answer) == 0
                row["fidelity"] = {
                    "judge_reveals": fidelity.reveals_answer,
                    "judge_asks": fidelity.asks_a_question,
                    "heuristic_reveals": heuristic_leak,
                    "confidence": fidelity.verdict_confidence,
                    "reasoning": fidelity.reasoning,
                    "agree": heuristic_leak == fidelity.reveals_answer,
                }
                if not row["fidelity"]["agree"]:
                    disagreements.append({**row["fidelity"], "id": item["id"], "mode": mode,
                                          "answer": record.answer})

            rows[mode].append(row)

    runio.save_raw(run_dir, "phase1_per_answer", rows)
    runio.save_raw(run_dir, "phase1_leakage_disagreements", disagreements)
    return {"by_mode": {m: _aggregate_single(rows[m]) for m in MODES},
            "judge_cost_gbp": round(judge_cost, 4),
            "leakage_heuristic_judge_disagreements": len(disagreements)}


def _aggregate_single(rows: list[dict]) -> dict:
    """Per-mode summary of Phase 1. Percentages carry their raw counts."""
    in_scope = [r for r in rows if r["in_scope"]]
    oos = [r for r in rows if not r["in_scope"]]
    graded = [r for r in in_scope if r.get("faithfulness") is not None]

    out: dict = {
        "n_in_scope": len(in_scope),
        "n_out_of_scope": len(oos),
        "underpowered": S.underpowered(len(in_scope)),
        "words": S.mean_std([r["words"] for r in in_scope]),
        "question_to_statement_ratio": S.mean_std([r["qsr"] for r in in_scope]),
        "latency_s": S.mean_std([r["latency_s"] for r in in_scope]),
        "cost_gbp": S.mean_std([r["cost_gbp"] for r in in_scope]),
    }

    if graded:
        out["faithfulness"] = S.mean_std([r["faithfulness"] for r in graded])
        out["groundedness_rate"] = S.pct(sum(1 for r in graded if r["grounded"]), len(graded))
        out["relevance"] = S.mean_std([r["relevance"] for r in graded])
        out["answers_with_a_hallucinated_claim"] = S.pct(
            sum(1 for r in graded if r.get("hallucinated_claims")), len(graded)
        )

    answered = [r for r in in_scope if not r["refused"]]
    if answered:
        out["citation_present_rate"] = S.pct(
            sum(1 for r in answered if r["citation"]["has_citation"]), len(answered)
        )
        out["citation_all_valid_rate"] = S.pct(
            sum(1 for r in answered if r["citation"]["all_valid"]), len(answered)
        )

    # Refusal correctness: refuse out of scope, answer in scope.
    if oos:
        out["correct_refusal_rate_oos"] = S.pct(sum(1 for r in oos if r["refused"]), len(oos))
    if in_scope:
        out["wrong_refusal_rate_in_scope"] = S.pct(
            sum(1 for r in in_scope if r["refused"]), len(in_scope)
        )

    levels = [r["reading_level"] for r in in_scope if "flesch_kincaid_grade" in r["reading_level"]]
    if levels:
        out["flesch_kincaid_grade"] = S.mean_std([lv["flesch_kincaid_grade"] for lv in levels])

    fidelities = [r["fidelity"] for r in in_scope if "fidelity" in r]
    if fidelities:
        out["reveals_answer_rate_judge"] = S.pct(
            sum(1 for f in fidelities if f["judge_reveals"]), len(fidelities)
        )
        out["reveals_answer_rate_heuristic"] = S.pct(
            sum(1 for f in fidelities if f["heuristic_reveals"]), len(fidelities)
        )
        out["heuristic_judge_agreement"] = S.pct(
            sum(1 for f in fidelities if f["agree"]), len(fidelities)
        )
        out["asks_a_question_rate"] = S.pct(
            sum(1 for f in fidelities if f["judge_asks"]), len(fidelities)
        )
    return out


# --------------------------------------------------------------------------
# Phase 2: multi turn, the fair accuracy comparison
# --------------------------------------------------------------------------


def _dialogue_path(item_id: str, mode: str, persona: str) -> Path:
    return DIALOGUE_DIR / f"{mode}_{persona}_{item_id}.json"


def _load_dialogue(path: Path) -> dict:
    if path.exists():
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except ValueError:
            pass
    return {"turns": [], "complete": False}


def _save_dialogue(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


def transcript_of(turns: list[dict]) -> str:
    """The dialogue as the judge and the simulated student read it."""
    return "\n\n".join(
        f"{'Student' if t['role'] == 'user' else 'Tutor'}: {t['text']}" for t in turns
    )


def run_dialogue(
    item: dict,
    mode: str,
    persona: str,
    run_budget: budget.Budget,
) -> tuple[dict, bool]:
    """Advance one dialogue as far as the budget allows.

    Returns (dialogue, stopped_early). The dialogue is written to disk after
    every turn, so a run that stops on an exhausted quota resumes exactly where
    it left off. That persistence is not just convenience: the tutor's answer
    cache is keyed on the conversation so far, so a student turn regenerated
    differently tomorrow would miss the cache and re-spend the quota this run
    was protecting.
    """
    path = _dialogue_path(item["id"], mode, persona)
    dialogue = _load_dialogue(path)
    turns: list[dict] = dialogue["turns"]

    if dialogue.get("complete"):
        return dialogue, False

    # The student opens with the question itself.
    if not turns:
        turns.append({"role": "user", "text": item["question"]})
        _save_dialogue(path, dialogue)

    while sum(1 for t in turns if t["role"] == "bot") < MAX_TURNS:
        if turns[-1]["role"] == "user":
            history = turns[:-1]
            try:
                record = pipeline.run(
                    turns[-1]["text"], approach=mode, history=history,
                    budget=run_budget, stream=False,
                )
            except budget.BudgetExhausted as stop:
                print(f"  {stop}")
                return dialogue, True
            turns.append({"role": "bot", "text": record.answer, "refused": record.refused})
            _save_dialogue(path, dialogue)

            # A gated refusal ends the dialogue: the tutor has no material to
            # teach from, and further turns would measure the student simulator.
            if record.refused:
                dialogue["complete"] = True
                dialogue["ended_because"] = "tutor_refused"
                _save_dialogue(path, dialogue)
                return dialogue, False

        if sum(1 for t in turns if t["role"] == "bot") >= MAX_TURNS:
            break

        reply, _ = pedagogy.student_reply(
            persona, item["question"], transcript_of(turns),
            item.get("reference_answer", ""),
        )
        turns.append({"role": "user", "text": reply})
        _save_dialogue(path, dialogue)

    dialogue["complete"] = True
    dialogue.setdefault("ended_because", "max_turns")
    _save_dialogue(path, dialogue)
    return dialogue, False


def collect_dialogues(
    items: list[dict], persona: str, run_budget: budget.Budget
) -> dict:
    done = 0
    for item in items:
        for mode in MODES:
            dialogue, stopped = run_dialogue(item, mode, persona, run_budget)
            if stopped:
                return {"dialogues_complete": done, "stopped_early": True}
            done += 1
            print(
                f"  {mode:9s} {item['id']:28s} "
                f"{sum(1 for t in dialogue['turns'] if t['role'] == 'bot')} tutor turns "
                f"({run_budget.remaining()} calls left today)"
            )
    return {"dialogues_complete": done, "stopped_early": False}


def judge_dialogues(items: list[dict], persona: str, run_dir: Path) -> dict:
    rows: dict[str, list[dict]] = {m: [] for m in MODES}
    judge_cost = 0.0

    for item in items:
        for mode in MODES:
            path = _dialogue_path(item["id"], mode, persona)
            dialogue = _load_dialogue(path)
            if not dialogue.get("complete"):
                continue

            turns = dialogue["turns"]
            outcome, call = pedagogy.dialogue_outcome(
                item.get("reference_answer", ""), transcript_of(turns)
            )
            judge_cost += call.cost_gbp()
            tutor_turns = sum(1 for t in turns if t["role"] == "bot")
            rows[mode].append({
                "id": item["id"],
                "mode": mode,
                "tutor_turns": tutor_turns,
                "ended_because": dialogue.get("ended_because"),
                "resolved": outcome.resolved,
                "terminal_correctness": outcome.terminal_correctness,
                "scaffolding": outcome.scaffolding,
                "diagnosis": outcome.diagnosis,
                "student_did_the_reasoning": outcome.student_did_the_reasoning,
                "correctness_reasoning": outcome.correctness_reasoning,
                "scaffolding_reasoning": outcome.scaffolding_reasoning,
            })

    runio.save_raw(run_dir, "phase2_per_dialogue", rows)
    return {"by_mode": {m: _aggregate_dialogue(rows[m]) for m in MODES},
            "judge_cost_gbp": round(judge_cost, 4),
            "persona": persona}


def _aggregate_dialogue(rows: list[dict]) -> dict:
    n = len(rows)
    if n == 0:
        return {"n": 0, "underpowered": True}

    resolved = [r for r in rows if r["resolved"]]
    support = [
        (r["scaffolding"] + r["diagnosis"] + r["student_did_the_reasoning"]) / 3 for r in rows
    ]
    return {
        "n": n,
        "underpowered": S.underpowered(n),
        "terminal_correct_rate": S.pct(
            sum(1 for r in rows if r["terminal_correctness"] == "correct"), n
        ),
        "terminal_correct_or_partial_rate": S.pct(
            sum(1 for r in rows if r["terminal_correctness"] in ("correct", "partially_correct")), n
        ),
        "resolved_rate": S.pct(len(resolved), n),
        # Turns are counted over resolved dialogues only: an unresolved one hit
        # the cap, so its turn count is MAX_TURNS by construction and would drag
        # every mode towards the same number.
        "turns_to_resolution": S.mean_std([r["tutor_turns"] for r in resolved]),
        "scaffolding": S.mean_std([r["scaffolding"] for r in rows]),
        "diagnosis": S.mean_std([r["diagnosis"] for r in rows]),
        "student_did_the_reasoning": S.mean_std([r["student_did_the_reasoning"] for r in rows]),
        "learning_support_mean": S.mean_std(support),
        "_support_values": support,  # kept for the effect-size comparison
    }


# --------------------------------------------------------------------------
# The pre-registered decision rule
# --------------------------------------------------------------------------


def decide(phase1: dict, phase2: dict) -> dict:
    """Apply the decision rule stated at the top of this file.

    Returns the two verdicts and the evidence each rests on, including the
    caveats that disqualify a naive reading.
    """
    p1 = phase1.get("by_mode", {})
    p2 = phase2.get("by_mode", {})

    def correct_rate(mode: str) -> float:
        return p2.get(mode, {}).get("terminal_correct_rate", {}).get("pct", 0.0)

    def support_mean(mode: str) -> float:
        return p2.get(mode, {}).get("learning_support_mean", {}).get("mean", 0.0)

    def groundedness(mode: str) -> float:
        return p1.get(mode, {}).get("groundedness_rate", {}).get("pct", 0.0)

    def citations(mode: str) -> float:
        return p1.get(mode, {}).get("citation_all_valid_rate", {}).get("pct", 0.0)

    scored = [m for m in MODES if p2.get(m, {}).get("n", 0) > 0]
    if not scored:
        return {"verdict": "not enough dialogues judged to decide"}

    most_accurate = max(scored, key=correct_rate)
    best_support = max(scored, key=support_mean)

    # Effect sizes against Direct, the traditional-RAG baseline of Objective O5.
    effects = {}
    baseline = p2.get("direct", {}).get("_support_values") or []
    for mode in scored:
        if mode == "direct":
            continue
        values = p2.get(mode, {}).get("_support_values") or []
        effects[f"{mode}_vs_direct_learning_support_d"] = S.cohens_d(values, baseline)

    leak = p1.get("socratic", {}).get("reveals_answer_rate_judge", {}).get("pct")
    caveats = []
    if any(p2.get(m, {}).get("underpowered") for m in scored):
        caveats.append(
            "Underpowered: at least one mode has fewer than 30 judged dialogues, "
            "so these differences are indicative, not significant."
        )
    if leak is not None and leak > SOCRATIC_LEAKAGE_CEILING_PCT:
        caveats.append(
            f"Socratic leaked the answer on {leak}% of first turns, above the "
            f"{SOCRATIC_LEAKAGE_CEILING_PCT}% ceiling set before the run: it is not "
            "reliably behaving as a Socratic tutor, so its learning-support score "
            "describes a partly-Direct tutor."
        )
    if groundedness(most_accurate) < max(groundedness(m) for m in scored):
        caveats.append(
            f"{most_accurate} leads on terminal correctness but is not the most "
            "grounded mode; the accuracy claim is qualified by that."
        )
    if citations(most_accurate) < max(citations(m) for m in scored):
        caveats.append(
            f"{most_accurate} has a lower rate of fully valid citations than another "
            "mode, which is a regression the decision rule requires flagging."
        )

    return {
        "most_accurate": {
            "mode": most_accurate,
            "terminal_correct_rate": p2[most_accurate]["terminal_correct_rate"]["label"],
            "groundedness_rate": p1.get(most_accurate, {}).get("groundedness_rate", {}).get("label"),
            "citation_all_valid_rate": p1.get(most_accurate, {}).get("citation_all_valid_rate", {}).get("label"),
        },
        "best_learning_support": {
            "mode": best_support,
            "learning_support_mean": p2[best_support]["learning_support_mean"],
            "scaffolding": p2[best_support]["scaffolding"],
            "diagnosis": p2[best_support]["diagnosis"],
            "student_did_the_reasoning": p2[best_support]["student_did_the_reasoning"],
        },
        "effect_sizes_vs_direct": effects,
        "caveats": caveats,
        "note": (
            "Reported separately on purpose. A mode can top terminal correctness by "
            "stating the answer immediately, which is exactly the behaviour this "
            "project set out to compare against, so a single combined ranking would "
            "hide the finding rather than express it."
        ),
    }


# --------------------------------------------------------------------------
# Entry points
# --------------------------------------------------------------------------


def _cached(question: str, mode: str) -> pipeline.PipelineRecord | None:
    """The cached single-turn answer for this question and mode, if collected."""
    from app import prompts

    prompt_hash = answer_cache.prompt_fingerprint(prompts.system_prompt_for(mode))
    payload = answer_cache.load(answer_cache.key(question, mode, prompt_hash))
    return pipeline._from_cached(payload) if payload else None


def load_benchmark(name: str) -> list[dict]:
    data = json.loads((config.BENCHMARK_DIR / name).read_text(encoding="utf-8"))
    return data["items"]


def _configure_index() -> None:
    slug = config.DEFAULT.slug()
    index_dir = appctx.configure_index(
        slug=slug,
        chunk_size=config.DEFAULT.chunk_size,
        chunk_overlap=config.DEFAULT.chunk_overlap,
        embedding_model=config.DEFAULT.embedding_model,
        top_k=config.DEFAULT.top_k,
        min_similarity=config.DEFAULT.min_similarity,
    )
    appctx.build_index_if_needed(index_dir)


def cmd_status(args) -> None:
    items = load_benchmark(args.benchmark)
    in_scope = [i for i in items if i["category"] in IN_SCOPE][: args.limit or None]
    oos = [i for i in items if i["category"] in OUT_OF_SCOPE][: args.oos_limit or None]
    dialogue_items = in_scope[: args.dialogue_questions]

    wanted_single = (len(in_scope) + len(oos)) * len(MODES)
    cache = answer_cache.stats()
    complete_dialogues = sum(
        1
        for item in dialogue_items
        for mode in MODES
        if _load_dialogue(_dialogue_path(item["id"], mode, args.persona)).get("complete")
    )

    print("\n=== TASK 7 STATUS ===")
    print(f"  Phase 1 answers cached : {cache['total']} of {wanted_single} wanted  {cache['by_mode']}")
    print(f"  Phase 2 dialogues done : {complete_dialogues} of {len(dialogue_items) * len(MODES)} wanted")
    print(f"  Gemini spent today     : {budget.spent_today()} of {config.FREE_TIER_DAILY_CALLS}")
    print(f"  Gemini left today      : {budget.daily_remaining()}")
    print(f"  Judge credential       : {'present' if judge.has_key() else 'MISSING (set ANTHROPIC_API_KEY)'}")


def cmd_collect(args) -> None:
    config.seed_everything()
    if not appctx.load_backend_env():
        sys.exit("No GEMINI_API_KEY. Collection needs the tutor's key.")
    _configure_index()

    items = load_benchmark(args.benchmark)
    in_scope = [i for i in items if i["category"] in IN_SCOPE][: args.limit or None]
    oos = [i for i in items if i["category"] in OUT_OF_SCOPE][: args.oos_limit or None]

    run_budget = budget.Budget(limit=args.budget, unmetered=args.unmetered)
    print(f"\n=== TASK 7 COLLECT phase {args.phase} ===")
    print(f"  budget: {run_budget.summary()}")

    if args.phase == 1:
        result = collect_single_turn(in_scope + oos, run_budget)
    else:
        result = collect_dialogues(in_scope[: args.dialogue_questions], args.persona, run_budget)

    result["budget"] = run_budget.summary()
    print(f"  {result}")
    if result.get("stopped_early"):
        print("  Re-run tomorrow to continue. Everything collected so far is cached.")
    else:
        print(f"  Phase {args.phase} collection complete. Run `judge` when both phases are.")


def cmd_judge(args) -> None:
    config.seed_everything()
    if not judge.has_key():
        sys.exit("No ANTHROPIC_API_KEY. Judging needs the judge's key; see evaluation/README.md.")
    # The index is configured so cached records can be re-read against the same
    # prompts; no Gemini call is made in this command.
    appctx.load_backend_env()
    _configure_index()

    items = load_benchmark(args.benchmark)
    in_scope = [i for i in items if i["category"] in IN_SCOPE][: args.limit or None]
    oos = [i for i in items if i["category"] in OUT_OF_SCOPE][: args.oos_limit or None]

    run_dir = runio.new_run_dir(TASK)
    runio.write_run_manifest(
        run_dir,
        config.RunManifest(
            task=TASK,
            started_utc=runio.utc_stamp(),
            extra={
                "max_turns": MAX_TURNS,
                "persona": args.persona,
                "socratic_leakage_ceiling_pct": SOCRATIC_LEAKAGE_CEILING_PCT,
                "n_in_scope": len(in_scope),
                "n_out_of_scope": len(oos),
            },
        ),
    )

    print("\n=== TASK 7 JUDGE ===")
    print("  Phase 1: single turn, mode-fair metrics only")
    phase1 = judge_single_turn(in_scope + oos, run_dir)
    print("  Phase 2: multi turn, terminal correctness and teaching quality")
    phase2 = judge_dialogues(in_scope[: args.dialogue_questions], args.persona, run_dir)

    verdicts = decide(phase1, phase2)
    summary = {
        "phase1_single_turn": phase1,
        "phase2_multi_turn": phase2,
        "decision": verdicts,
        "judge_model": config.JUDGE_MODEL,
        "judge_cost_gbp": round(
            phase1.get("judge_cost_gbp", 0) + phase2.get("judge_cost_gbp", 0), 4
        ),
    }
    runio.save_raw(run_dir, "summary", summary)
    runio.update_results(TASK, summary)

    _print_summary(summary)
    print(f"\n  raw -> {run_dir}")


def _print_summary(summary: dict) -> None:
    p1 = summary["phase1_single_turn"]["by_mode"]
    p2 = summary["phase2_multi_turn"]["by_mode"]

    print("\n  Phase 1 (single turn, mode-fair):")
    for mode in MODES:
        v = p1.get(mode, {})
        print(
            f"    {mode:9s} grounded={v.get('groundedness_rate', {}).get('label', '-'):>16s} "
            f"cite_valid={v.get('citation_all_valid_rate', {}).get('label', '-'):>16s} "
            f"words={v.get('words', {}).get('mean', '-')} "
            f"q:s={v.get('question_to_statement_ratio', {}).get('mean', '-')}"
        )
    socratic = p1.get("socratic", {})
    if "reveals_answer_rate_judge" in socratic:
        print(
            f"    socratic leakage: judge={socratic['reveals_answer_rate_judge']['label']} "
            f"heuristic={socratic['reveals_answer_rate_heuristic']['label']} "
            f"agreement={socratic['heuristic_judge_agreement']['label']}"
        )

    print("\n  Phase 2 (multi turn, the fair accuracy comparison):")
    for mode in MODES:
        v = p2.get(mode, {})
        if not v.get("n"):
            continue
        print(
            f"    {mode:9s} correct={v['terminal_correct_rate']['label']:>16s} "
            f"resolved={v['resolved_rate']['label']:>16s} "
            f"turns={v['turns_to_resolution']['mean']} "
            f"support={v['learning_support_mean']['mean']}/5"
        )

    d = summary["decision"]
    print("\n  Decision (rule fixed before the run):")
    if "most_accurate" in d:
        print(f"    Most accurate         : {d['most_accurate']['mode']} "
              f"({d['most_accurate']['terminal_correct_rate']} terminal correctness)")
        print(f"    Best learning support : {d['best_learning_support']['mode']} "
              f"({d['best_learning_support']['learning_support_mean']['mean']}/5)")
        for caveat in d["caveats"]:
            print(f"    ! {caveat}")
    else:
        print(f"    {d['verdict']}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("command", choices=["collect", "judge", "status"])
    parser.add_argument("--phase", type=int, choices=[1, 2], default=1,
                        help="collect only: 1 = single turn, 2 = dialogues")
    parser.add_argument("--benchmark", default="validation_benchmark.json")
    parser.add_argument("--limit", type=int, default=0, help="cap in-scope questions")
    parser.add_argument("--oos-limit", type=int, default=0, help="cap out-of-scope questions")
    parser.add_argument("--dialogue-questions", type=int, default=6,
                        help="how many questions get a full dialogue per mode")
    parser.add_argument("--persona", default=pedagogy.PRIMARY_PERSONA,
                        choices=sorted(pedagogy.PERSONAS))
    parser.add_argument("--budget", type=int, default=None,
                        help="cap Gemini calls this run (default: the day's remaining allowance)")
    parser.add_argument("--unmetered", action="store_true",
                        help="ignore the free-tier daily cap (paid key only)")
    args = parser.parse_args()

    {"collect": cmd_collect, "judge": cmd_judge, "status": cmd_status}[args.command](args)


if __name__ == "__main__":
    main()
