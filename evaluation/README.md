# Evaluation suite

Reproducible measurement of the RAG study tutor against the module actually
indexed in `backend/data/uploads/`: **CO1101**, an introductory computing module
(28 PDFs, 542 pages).

It answers the project's research questions rather than only reporting IR
metrics:

| Question | Where it is answered |
|---|---|
| **RQ1** Can the tutor answer reliably from internal material alone? | Task 3 (retrieval), Task 7 Phase 1 (groundedness, citations) |
| **RQ2** Does Socratic tutoring improve learning support over direct answers? | **Task 7 Phase 2** (the headline study) |
| **RQ3** How faithful does the LLM stay to retrieved content? | Task 7 Phase 1 faithfulness, `harness/rag_triad.py` |
| **RQ4** What are the common failure modes? | Task 5 (scope/refusal), Task 7 (leakage, hallucinated claims) |

> **Corpus note.** The original brief referred to a Cloud Computing module in
> `./data/module/`. That path does not exist; the indexed corpus is CO1101. The
> shipped `min_similarity = 0.48` was tuned on the Cloud Computing deck, which
> is not in this index, so Task 5 re-derives it for this corpus rather than
> assuming it transfers.

## Two constraints that shape everything here

**1. The Gemini key is on the free tier: ~20 `gemini-2.5-flash` requests per
day** (measured, confirmed by a live 429), at 5 requests/minute. The mode study
needs more calls than that, so it is a schedule rather than a run:

- every tutor answer is written to `results/artifacts/answers/` the moment it
  is generated, keyed by question, mode, pipeline config **and the hash of the
  system prompt that produced it**;
- `harness/budget.py` keeps a durable per-UTC-day ledger of Gemini calls, so a
  run stops cleanly when the day's allowance is gone and tomorrow's continues;
- collection and judging are separate commands.

**2. The judge runs on Claude, a different provider from the Gemini tutor.**
That removes the self-preference bias that capped every judged metric at
MODERATE while the judge was Gemini 2.5 Pro, and it keeps judging off the quota
above, so the day's Gemini allowance is spent entirely on the system under test.
The simulated student in the multi-turn phase runs on Claude too, so the tutor
is never both sides of a conversation it is being graded on.

## Layout

```
harness/            reusable machinery
  config.py           pinned params, models, pricing, quotas, seeds (copied into every run)
  appctx.py           brings the real backend pipeline in against a dedicated index
  pipeline.py         stage-by-stage instrumented copy of the tutor pipeline
  instrumented.py     Gemini calls that capture tokens/TTFT (production discards them)
  budget.py           the free-tier daily ledger and the run gate
  answer_cache.py     durable per-answer cache, so a week-long collection happens once
  judge.py            the Claude judge: client, structured output, cost
  rag_triad.py        context relevance / groundedness / answer relevance
  quality_metrics.py  faithfulness, correctness, context precision and recall
  pedagogy.py         mode fidelity, dialogue outcome, the simulated student
  retrieval_metrics.py  hit@k, recall@k, precision@k, MRR
  text_features.py    LLM-free features: length, question ratio, reading level, citations
  stats.py            mean/SD, percentiles, effect sizes, the underpowered flag
  runio.py            timestamped run dirs + merged results.json
scripts/            one entry point per task
benchmark/          the question set with ground-truth pages
index/              dedicated, reproducible FAISS indexes (never touches backend/data)
results/
  raw/<task>_<UTC>/   every raw model output; never overwritten between runs
  artifacts/          answers and dialogues, generated once and reused
  results.json        machine-readable, merged by task
  REPORT.md           human-readable tables and commentary
  CV_METRICS.md       every metric with a defensibility rating
```

## Running it

From the **repo root**, with the backend virtualenv:

```bash
# one time: the extra dependencies (anthropic, textstat, psutil)
backend/.venv/Scripts/python.exe -m pip install -r evaluation/requirements-eval.txt

# one time: build the dedicated index (~5 minutes on CPU; every task reuses it)
backend/.venv/Scripts/python.exe -m evaluation.harness.build_worker --slug cs600_ov100_bge-m3

# free: corpus stats, retrieval metrics, the refusal-threshold sweep
backend/.venv/Scripts/python.exe -m evaluation.scripts.task1_corpus
backend/.venv/Scripts/python.exe -m evaluation.scripts.task3_retrieval
backend/.venv/Scripts/python.exe -m evaluation.scripts.task5_scope

# the mode study: collect today's slice, then check what is left
backend/.venv/Scripts/python.exe -m evaluation.scripts.task7_modes collect --phase 1
backend/.venv/Scripts/python.exe -m evaluation.scripts.task7_modes status

# once collection is done: grade it (Anthropic only, no Gemini)
backend/.venv/Scripts/python.exe -m evaluation.scripts.task7_modes judge

# everything, in order
backend/.venv/Scripts/python.exe -m evaluation.scripts.run_all
```

Keys: `GEMINI_API_KEY` for collection, `ANTHROPIC_API_KEY` for judging. Both
live in `backend/.env`; the app ignores the Anthropic one.

Check the judge is reachable and calibrated before spending anything on it:

```bash
backend/.venv/Scripts/python.exe -m evaluation.harness.rag_triad
```

It grades one grounded and one hallucinated answer over the same context, and
should score them 1 and 0 for groundedness respectively.

## The mode study (Task 7)

The one thing to understand before reading its numbers:

> **Single-turn accuracy is a rigged comparison.** Direct mode must win it,
> because Hint and Socratic withhold the answer on purpose. A result claiming
> "Direct is the most accurate mode" from one turn per question has measured the
> experimental design, not the tutor.

So the study runs in two phases and reports two verdicts, under a decision rule
fixed before the run (stated at the top of `scripts/task7_modes.py`):

- **Phase 1, single turn** measures only mode-fair things: groundedness,
  citation validity, refusal correctness on out-of-scope questions, and whether
  each mode does its own job (Socratic leakage, question-to-statement ratio,
  length, reading level). Leakage is measured two ways, a heuristic (the reply
  asks no question) and a judge verdict, with disagreements reported as examples
  rather than averaged away.
- **Phase 2, multi turn** is the fair accuracy comparison. A simulated student
  (default persona: *confused* — the one who is actually being taught) talks to
  each mode for up to four tutor turns, and the judge grades the **whole
  dialogue**: terminal correctness against the reference answer, turns to
  resolution, and three teaching ratings (scaffolding, diagnosis, how much of
  the reasoning the student did).

`most accurate` and `best learning support` are reported separately and never
combined. A mode that tops correctness by simply telling the student the answer
has failed the premise of the project, and the report says so rather than
crowning it.

## Ground rules honoured here

- **Seeds fixed** (`config.GLOBAL_SEED`); local RNG, numpy and torch seeded.
  LLM calls are not bit-reproducible even at temperature 0, which is why every
  LLM-touching metric carries its n and, where repeated, its SD.
- **Temperatures set explicitly and recorded** (generation 0.2, faithfulness
  0.0); the judge's effort level is recorded in every manifest.
- **n reported next to every number**; percentages always carry raw counts
  (`94% (47/50)`); metrics with n < 30 are flagged underpowered.
- **Model, embedding, chunk, overlap, top-k, quota** logged into
  `manifest.json` in each run directory, so a figure collected across several
  free-tier days is not mistaken for one uninterrupted run.
- **Raw outputs are never overwritten**; each run gets its own UTC-timestamped
  directory.
- The system under test is **not modified** during measurement. Token and TTFT
  capture is done by an instrumented *copy* of the LLM call, not by editing the
  app; every other stage calls the application's own functions.

## Not restored from the earlier suite

The previous version of this suite also had a RAGAS/DeepEval cross-check of the
custom metrics, a no-retrieval baseline, chunking ablations, and a study-material
generation task. They are not here: the cross-check compared our metrics against
libraries that would need to be re-pointed at the new judge, and the rest were
never run for real on the free tier. `git show d4afd58:evaluation/` has them if
they are wanted back.
