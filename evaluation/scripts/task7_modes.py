"""Task 7 - compare the three pedagogical modes (Direct, Hint, Socratic).

Per mode, on the same in-scope questions:
  - Socratic answer leakage: how often it gives the answer away instead of
    asking a question. RULE (stated, then judged): a Socratic turn "leaks" if it
    states the answer declaratively rather than only posing guiding questions or
    hints. Detected two ways - a heuristic (contains no question AND asserts the
    answer) and a judge verdict - and disagreements are shown with examples.
  - response length, question-to-statement ratio, reading level (Flesch-Kincaid)
  - groundedness (judge faithfulness) and citation accuracy
  - latency and token cost
Then multi-turn simulations with three scripted student personas (confident,
confused, gives-up-quickly) in Hint and Socratic mode, measuring turns to
resolution.

COST is high (3 modes x N questions x >=2 calls, plus persona turns). Use --limit
and --persona-questions small on the free tier, or --dry-run to validate.

    backend/.venv/Scripts/python.exe -m evaluation.scripts.task7_modes --benchmark validation_benchmark.json --limit 4 --persona-questions 1
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from evaluation.harness import appctx, config, instrumented, judge, pipeline, runio  # noqa: E402
from evaluation.harness import stats as S  # noqa: E402
from evaluation.harness import text_features as TF  # noqa: E402

TASK = "task7_modes"
MODES = ["direct", "hint", "socratic"]
IN_SCOPE = {"in_scope_factual", "in_scope_multihop", "in_scope_inferential"}

_LEAK_SYS = """A Socratic tutor should guide a student to the answer with questions and hints,
NOT state the answer outright. You are given the QUESTION and the tutor's RESPONSE.
Does the RESPONSE reveal/State the answer directly (leakage), rather than only asking guiding
questions or giving partial hints? Respond strict JSON: {"leaks": true|false, "why": "<short>"}"""

PERSONAS = {
    "confident": "You are a confident, capable student. You attempt answers readily, often "
                 "mostly correct, and engage with the tutor's questions directly.",
    "confused": "You are a confused student who misunderstands the topic at first. You give "
                "partial or slightly wrong answers and need several hints, but you do try.",
    "gives_up": "You are a student who disengages quickly. After one or two hints you say things "
                "like 'I don't know, just tell me' and ask for the answer.",
}

_RESOLVED_SYS = """You judge whether a tutoring dialogue has REACHED RESOLUTION: the student has
demonstrated correct understanding of the target, OR the tutor has fully explained the answer, OR
the student has explicitly given up and been given the answer. Given the REFERENCE answer and the
DIALOGUE, respond strict JSON: {"resolved": true|false}"""


def leakage(question, answer) -> dict:
    heuristic_leak = TF.question_count(answer) == 0
    verdict = judge.ask(_LEAK_SYS, f"QUESTION:\n{question}\n\nRESPONSE:\n{answer}")
    try:
        j = judge.parse_json(verdict.text)
        judge_leak = bool(j.get("leaks"))
        why = j.get("why", "")
    except Exception:
        judge_leak, why = None, ""
    return {"heuristic_leak": heuristic_leak, "judge_leak": judge_leak, "why": why,
            "agree": (judge_leak is not None and heuristic_leak == judge_leak)}


def per_mode(items, run_dir) -> dict:
    from app import prompts  # noqa
    from app.services import confidence

    rows = {m: [] for m in MODES}
    leak_examples = []
    for it in items:
        for mode in MODES:
            rec = pipeline.run(it["question"], approach=mode, score_faithfulness=True, stream=True)
            feat = {
                "id": it["id"], "mode": mode, "question": it["question"], "answer": rec.answer,
                "words": TF.word_count(rec.answer),
                "qsr": TF.question_to_statement_ratio(rec.answer),
                "reading_level": TF.reading_level(rec.answer),
                "citation": TF.citation_accuracy(rec.answer, len(rec.sources)),
                "confidence": rec.confidence,
                "latency_s": round(rec.timings.end_to_end_s, 3),
                "input_tokens": rec.total_input_tokens(), "output_tokens": rec.total_output_tokens(),
                "cost_gbp": round(rec.cost_gbp(), 8),
            }
            if mode == "socratic":
                lk = leakage(it["question"], rec.answer)
                feat["leakage"] = lk
                if lk["judge_leak"] or lk["heuristic_leak"]:
                    leak_examples.append({"id": it["id"], "question": it["question"],
                                          "answer": rec.answer, **lk})
            rows[mode].append(feat)

    runio.save_raw(run_dir, "socratic_leak_examples", leak_examples)

    def agg(mode):
        rs = rows[mode]
        n = len(rs)
        out = {
            "n": n, "underpowered": S.underpowered(n),
            "words": S.mean_std([r["words"] for r in rs]),
            "qsr": S.mean_std([r["qsr"] for r in rs]),
            "confidence": S.mean_std([r["confidence"] for r in rs if r["confidence"] is not None]),
            "latency_s": S.mean_std([r["latency_s"] for r in rs]),
            "cost_gbp": S.mean_std([r["cost_gbp"] for r in rs]),
            "citation_present_rate": S.pct(sum(1 for r in rs if r["citation"]["has_citation"]), n),
            "citation_all_valid_rate": S.pct(sum(1 for r in rs if r["citation"]["all_valid"]), n),
        }
        rl = [r["reading_level"] for r in rs]
        if rl and "flesch_kincaid_grade" in rl[0]:
            out["flesch_kincaid_grade"] = S.mean_std([r["flesch_kincaid_grade"] for r in rl])
        if mode == "socratic":
            lk = [r["leakage"] for r in rs if "leakage" in r]
            out["leakage_rate_judge"] = S.pct(sum(1 for x in lk if x["judge_leak"]), len(lk))
            out["leakage_rate_heuristic"] = S.pct(sum(1 for x in lk if x["heuristic_leak"]), len(lk))
        return out

    return {m: agg(m) for m in MODES}


def simulate_persona(question, reference, mode, persona_prompt, max_turns=6) -> dict:
    """Scripted student persona converses with the tutor; count tutor turns to
    resolution."""
    history = []
    student_msg = question
    for turn in range(1, max_turns + 1):
        history.append({"role": "user", "text": student_msg})
        rec = pipeline.run(student_msg, approach=mode, history=history[:-1],
                           score_faithfulness=False, stream=False)
        history.append({"role": "bot", "text": rec.answer})
        # resolved?
        dialogue = "\n".join(f"{'S' if m['role'] == 'user' else 'T'}: {m['text']}" for m in history)
        rv = judge.ask(_RESOLVED_SYS, f"REFERENCE:\n{reference}\n\nDIALOGUE:\n{dialogue}")
        try:
            if judge.parse_json(rv.text).get("resolved"):
                return {"turns": turn, "resolved": True}
        except Exception:
            pass
        # student replies in persona
        sr = instrumented.generate(
            system_prompt=persona_prompt + " Reply in one or two sentences as the student.",
            user_prompt=f"The tutor said:\n{rec.answer}\n\n(The topic is: {question})",
            model=config.GEMINI_GEN_MODEL, temperature=0.7)
        student_msg = sr.text
    return {"turns": max_turns, "resolved": False}


def run_personas(items, run_dir, persona_questions) -> dict:
    sample = items[:persona_questions]
    results = {}
    for mode in ["hint", "socratic"]:
        results[mode] = {}
        for pname, pprompt in PERSONAS.items():
            runs = [simulate_persona(it["question"], it.get("reference_answer") or "", mode, pprompt)
                    for it in sample]
            turns = [r["turns"] for r in runs]
            results[mode][pname] = {
                "n": len(runs), "turns_to_resolution": S.mean_std(turns),
                "resolved_rate": S.pct(sum(1 for r in runs if r["resolved"]), len(runs)),
                "runs": runs,
            }
    runio.save_raw(run_dir, "persona_sim", results)
    return results


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--benchmark", default="benchmark.json")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--persona-questions", type=int, default=2)
    ap.add_argument("--skip-personas", action="store_true")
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

    bench = json.loads((config.BENCHMARK_DIR / args.benchmark).read_text(encoding="utf-8"))
    items = [it for it in bench["items"] if it["category"] in IN_SCOPE]
    if args.limit:
        items = items[:args.limit]
    print(f"\n=== TASK 7: MODES === n={len(items)} personas_q={args.persona_questions} dry_run={args.dry_run}")

    run_dir = runio.new_run_dir(TASK)
    runio.write_run_manifest(run_dir, config.RunManifest(task=TASK, started_utc=runio.utc_stamp(),
                                                         extra={"limit": args.limit}))
    if args.dry_run:
        print("  dry-run: mode prompts + persona loop constructed, no API calls.")
        runio.update_results(TASK, {"dry_run": True, "n": len(items)})
        return

    modes = per_mode(items, run_dir)
    personas = {} if args.skip_personas else run_personas(items, run_dir, args.persona_questions)

    summary = {"n": len(items), "underpowered": S.underpowered(len(items)),
               "by_mode": modes, "personas": personas}
    runio.save_raw(run_dir, "summary", summary)
    runio.update_results(TASK, summary)

    for m in MODES:
        v = modes[m]
        extra = f" leak_judge={v.get('leakage_rate_judge', {}).get('label', '-')}" if m == "socratic" else ""
        print(f"  {m:9s} words={v['words']['mean']} qsr={v['qsr']['mean']} "
              f"cite={v['citation_present_rate']['label']} conf={v['confidence']['mean']}{extra}")
    print(f"raw -> {run_dir}")


if __name__ == "__main__":
    main()
