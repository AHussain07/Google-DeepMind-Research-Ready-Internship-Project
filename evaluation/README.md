# Evaluation suite

Reproducible measurements of the RAG study tutor's **scale, speed, cost and
quality**, against the module actually indexed in `backend/data/uploads/`
(CO1101, an introductory computing module: 28 PDFs, 542 pages).

> **Corpus note.** The original brief referred to a Cloud Computing module in
> `./data/module/`. That path does not exist; the indexed corpus is CO1101. The
> shipped `min_similarity = 0.48` was tuned on a different (Cloud Computing)
> deck that is not in this index, so Task 5 re-derives it for this corpus rather
> than assuming it transfers. See `results/REPORT.md`.

## Layout

```
harness/     reusable machinery
  config.py        pinned params, models, pricing, seeds (copied into every run)
  appctx.py        brings the real backend pipeline in against a dedicated index
  pipeline.py      stage-by-stage instrumented copy of the tutor pipeline
  instrumented.py  Gemini calls that capture tokens / TTFT (production discards them)
  judge.py         Gemini 2.5 Pro judge (a different model from the generator)
  benchmark_gen.py benchmark authoring
  runio.py         timestamped run dirs + merged results.json
  stats.py         mean/std, percentiles, effect sizes
scripts/     one entry point per task (task1_corpus.py … task10_generate.py, run_all.py)
benchmark/   benchmark.json + HUMAN_REVIEW.md
index/       dedicated, reproducible FAISS indexes (never touches backend/data)
results/
  raw/<task>_<UTC>/   every raw model output; never overwritten between runs
  results.json        machine-readable, merged by task
  REPORT.md           human-readable tables + commentary
  CV_METRICS.md       every metric with a defensibility rating
```

## Running it

From the **repo root**, with the backend virtualenv:

```bash
# one-time: extra deps for Tasks 4 and 7
backend/.venv/Scripts/python.exe -m pip install -r evaluation/requirements-eval.txt

# build the dedicated index once (reused by every task)
backend/.venv/Scripts/python.exe -m evaluation.harness.build_worker --slug cs600_ov100_bge-m3

# individual tasks
backend/.venv/Scripts/python.exe -m evaluation.scripts.task1_corpus
backend/.venv/Scripts/python.exe -m evaluation.scripts.task6_latency --warm-n 20
backend/.venv/Scripts/python.exe -m evaluation.scripts.task2_benchmark --target 40
# … tasks 3, 4, 5, 7, 8, 9, 10

# everything, end to end
backend/.venv/Scripts/python.exe -m evaluation.scripts.run_all --reps 3
```

## Ground rules honoured here

- **Seeds fixed** (`config.GLOBAL_SEED`); local RNG, numpy and torch seeded.
  LLM calls are *not* bit-reproducible even at temperature 0, which is why every
  LLM-touching metric is repeated and reported as mean ± SD.
- **Temperatures set explicitly and recorded** (generation 0.2, faithfulness 0.0,
  judge 0.0).
- **n reported next to every number**; percentages always carry raw counts
  (`94% (47/50)`); metrics with n < 30 are flagged underpowered.
- **Model/embedding/chunk/overlap/top-k logged** into `manifest.json` in each run
  directory.
- **Raw outputs are never overwritten**; each run gets its own UTC-timestamped
  directory.
- The system under test is **not modified** during measurement. Token/TTFT
  capture is done by an instrumented *copy* of the LLM call, not by editing the
  app.

## Judge

The LLM judge is **Gemini 2.5 Pro**, deliberately different from the generator
(**Gemini 2.5 Flash**). It is the same provider, so every judged metric carries a
shared-bias caveat and is capped at MODERATE defensibility in `CV_METRICS.md`.
