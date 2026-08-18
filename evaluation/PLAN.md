# Evaluation plan — Internet and Cloud Computing corpus

A staged plan for measuring answer quality against the newly indexed module,
with costs, commands, and the decision points that need a human.

Written 2026-08-13, after the CO1101 corpus was replaced with 10 Internet and
Cloud Computing lectures.

---

## 0. What changed, and what is now stale

The indexed corpus is now **10 lectures, 485 pages, 15,749 words**:

| Pages | Words | Lecture |
|---|---|---|
| 105 | 2,456 | 07 CAP Theorem |
| 98 | 2,105 | 02 Distributed Computing and Cloud Architectures |
| 61 | 2,007 | 01 Introduction to Cloud Computing |
| 47 | 2,458 | 09 Hadoop and Spark |
| 45 | 1,161 | 04 Docker Containers |
| 32 | 1,446 | 03 Virtualization 2 |
| 27 | 1,067 | 09 Big Data |
| 25 | 539 | 03 Virtualization 1 |
| 24 | 1,139 | 06 Concurrency and Scalability 1 |
| 21 | 1,371 | 06 Consistency and Scalability 2 |

**Everything corpus-specific in the current results is void.** The benchmark
(`validation_benchmark.json`) asks about HTML, CSS and the Unix shell. The
`min_similarity = 0.56` was swept on CO1101. `results.json` and `REPORT.md`
describe a corpus that is no longer indexed. None of the harness is stale —
only the numbers and the question set.

This corpus is a better test bed than CO1101 in one important way: it is
**theory-heavy and conceptually layered**. Virtualization → containers → CAP →
consistency → Hadoop is a genuine dependency chain, which is what makes
multi-hop and inferential questions possible, and those are exactly the
questions where a Socratic tutor should beat a direct answer.

---

## 1. The blocking finding: the pipeline cannot read most of this module

Measured over all 485 pages:

| Words extracted per slide | Slides | Share |
|---|---|---|
| 0 (dropped entirely) | 15 | 3.1% |
| 1–9 (a title and a slide number) | 97 | 20.0% |
| 10–24 | 114 | 23.5% |
| 25–49 | 144 | 29.7% |
| 50–99 | 104 | 21.4% |
| 100+ | 11 | 2.3% |

**439 of 485 slides contain images.** Slide 19 of the Hadoop lecture extracts as
exactly `"19\nTypical Hadoop Cluster"` while carrying a 1268×935 diagram that
holds the entire content of the slide. The PDFs are accessibility-tagged but
contain **zero** `/Alt` and zero `/ActualText` entries, so there is nothing to
recover without reading the images themselves.

Three consequences that shape the whole plan:

1. **~110 chunks (23%) are noise** — a slide number plus a heading. They carry
   just enough lexical signal to be retrieved ("Typical Hadoop Cluster" matches
   a query about Hadoop clusters) and nothing to answer with.
2. **The refusal threshold will behave differently.** A 4-word title chunk that
   closely matches a query can score very high cosine similarity while being
   worthless, so the in-scope/out-of-scope separation that worked on CO1101 may
   not hold here. It must be re-swept, not assumed.
3. **A large part of the module's actual teaching is invisible.** Architecture
   diagrams, the CAP triangle, the MapReduce flow, container-vs-VM stacks.

So an evaluation run today would substantially measure **ingestion**, not
tutoring. That is worth knowing — but it is worth more to measure it *and* fix
it, which is why Stage 4 exists and why it is the most interesting result
available from this corpus.

---

## 2. The staged plan

### Stage 0 — Corpus baseline · free · ~20 min

Rebuild the dedicated eval index against the new corpus and record its shape.

```bash
backend/.venv/Scripts/python.exe -m evaluation.harness.build_worker --slug icc_cs600_ov100_bge-m3
backend/.venv/Scripts/python.exe -m evaluation.scripts.task1_corpus
```

Deliverable: corpus and chunk statistics, plus the slide-density table above as
a recorded artefact rather than an ad-hoc measurement.

**Decision point:** if the density table looks as above, Stage 4 is not
optional — the headline result of this evaluation should be the ingestion delta.

---

### Stage 1 — Author the benchmark · ~£1.50 · ~1 hour + review

This is the one piece of tooling that needs restoring:
`git show d4afd58:evaluation/harness/benchmark_gen.py` and
`.../scripts/task2_benchmark.py`. It authored questions on Gemini; it should be
re-pointed at the Claude judge instead — better questions, and it keeps
authoring off the generation path so the tutor never sees its own examiner.

**Target: 90 questions.** That puts the aggregate in-scope set at n = 60, which
clears the n ≥ 30 bar for the headline metrics for the first time in this
project. Per-category n stays indicative.

The taxonomy matters more than the count on a theory-heavy module:

| Category | n | What it tests | Example |
|---|---|---|---|
| `in_scope_definitional` | 12 | Straight recall | "What are the three guarantees in the CAP theorem?" |
| `in_scope_conceptual` | 14 | Understanding, not lookup | "Why can a partitioned system not offer both consistency and availability?" |
| `in_scope_comparative` | 12 | Cross-concept reasoning | "How does container isolation differ from hypervisor isolation?" |
| `in_scope_multihop` | 12 | Spans ≥2 lectures | "How does the consistency model in Lecture 6 constrain HDFS's design?" |
| `in_scope_applied` | 10 | Transfer to a scenario | "A service needs strong consistency across regions. What does CAP say you trade?" |
| `diagram_dependent` | 10 | **Deliberately expected to fail** — answerable only from a figure | "In the typical Hadoop cluster diagram, what sits between the client and the DataNodes?" |
| `oos_adjacent` | 10 | Cloud topics *not* in these 10 lectures | "How does Kubernetes handle pod autoscaling?" |
| `oos_unrelated` | 5 | Clearly outside | "What is the offside rule in football?" |
| `ambiguous` | 5 | Context-free fragments | "Explain the second one." |

The `diagram_dependent` category is the instrument for Stage 4: it should score
near-zero before the ingestion fix and materially higher after. Without it the
ablation has nothing sharp to move.

Every in-scope item needs a **reference answer** and **ground-truth locations**
(document + page). Authoring drafts these; a human must review them — the
ground truth is what every retrieval metric is measured against, and an LLM's
idea of which page answers a question is not evidence.

> **This stage needs your time, not just credits.** Budget an hour to review
> the 90 items. Wrong ground truth silently corrupts every number downstream.

---

### Stage 2 — Retrieval and scope control · free · ~15 min

No API calls: embeddings are local, and the refusal gate runs before the model.

```bash
backend/.venv/Scripts/python.exe -m evaluation.scripts.task3_retrieval --benchmark icc_benchmark.json
backend/.venv/Scripts/python.exe -m evaluation.scripts.task5_scope --benchmark icc_benchmark.json
```

Produces hit@k, recall@k, precision@k, MRR per category, and a re-derived
`min_similarity` for this corpus.

**Expect this to move.** On CO1101 the sweep changed the shipped threshold from
0.48 to 0.56. With 23% title-only chunks, the distributions here may overlap
much more, and the honest outcome may be "no threshold separates cleanly on this
corpus" — which is itself a reportable finding about slide-based material.

**Decision point:** update `min_similarity` in `backend/app/config.py` to
whatever this sweep recommends *before* Stage 3, since every mode-study answer
inherits the gate's behaviour.

---

### Stage 3 — The mode study · ~£5 · ~1 hour wall clock

The headline: which tutoring style answers most accurately, and which teaches
best, reported separately under the rule fixed in `task7_modes.py`.

```bash
# with a paid Gemini key: no daily cap, no rate limiter
backend/.venv/Scripts/python.exe -m evaluation.scripts.task7_modes collect --phase 1 \
    --benchmark icc_benchmark.json --unmetered
backend/.venv/Scripts/python.exe -m evaluation.scripts.task7_modes collect --phase 2 \
    --benchmark icc_benchmark.json --dialogue-questions 15 --unmetered
backend/.venv/Scripts/python.exe -m evaluation.scripts.task7_modes judge \
    --benchmark icc_benchmark.json --dialogue-questions 15
```

Phase 2 at 15 questions × 3 modes gives n = 15 per mode — still underpowered,
and it is the expensive half. If the budget stretches, raise it; that is the
single most valuable place to spend more.

---

### Stage 4 — The ingestion ablation · ~£0.15 + ~£5 to re-measure · half a day

The contribution this corpus makes possible, and the reason it is worth using a
slide-heavy module rather than a prose one.

**Intervention: built and verified** (`backend/app/services/vision.py`).
Ingestion renders each picture-bearing slide and writes what it shows into that
page's text before chunking. It selects **273 of 485 pages** on this corpus,
skipping the 212 that already have usable text, and recovers all 15 pages that
were previously dropped from the index entirely. Cost measured at ~£0.15 for the
whole corpus.

Verified on real slides before committing to a full run:

| Slide | Text layer before | After |
|---|---|---|
| Hadoop 13 | `"13"` | The full MapReduce worked example, with values (`are [1 1]` → `are 2`) |
| Virtualization 9 | title only | The x86 privilege-ring diagram: Ring 0 "OS", Ring 3 "User Apps", direct execution |
| Consistency 10 | title only | The `transferMoney` code listing, transcribed |
| Docker 13 | bullets + logo | `NO FIGURE` — correctly skipped, text already indexed |
| Hadoop 19 | title only | One sentence: a photograph of a server room |

The last two rows are the ones that took iteration: the describer initially
re-transcribed bullet text that was already indexed, and inventoried the ceiling
tiles in a stock photograph. Both now cost nothing.

**Design:** hold everything else fixed — same embeddings, same chunker, same
prompts, same benchmark, same judge, same seeds. Rebuild the index under a
second slug (`icc_vision_cs600_ov100_bge-m3`) and re-run Stages 2 and 3 against
it. The comparison is then a clean A/B on one variable.

**What it should move**, stated in advance so it is a prediction rather than a
post-hoc reading:

- `diagram_dependent` questions: near-zero → materially answerable. The sharpest
  signal, which is why the category exists.
- Retrieval precision@k: **up**, because title-only chunks stop winning.
- Groundedness: **up**, because the model stops being handed chunks with nothing
  in them.
- Refusal rate on in-scope questions: **down**.
- `min_similarity`: will need re-sweeping again — richer chunks shift the
  distributions.

Model choice for the vision pass: Gemini 2.5 Flash, the app's own provider, at
~£0.15 for the 273 qualifying pages. On the samples above its transcriptions
were accurate down to the individual values in the MapReduce example, so there
is no case for paying more unless a spot-check of the harder architecture
diagrams says otherwise. `VISION_MODEL` and `VISION_ZOOM` are the knobs if it
does.

---

## 3. Costs

Anchored on measurement where possible: the judge's cost per call is measured
(£0.0151 for two RAG Triad calls); Gemini generation is estimated from list
prices and token counts recorded in the earlier instrumented run.

| Stage | Gemini calls | Anthropic calls | Cost |
|---|---|---|---|
| 0 — corpus baseline | 0 | 0 | **£0.00** |
| 1 — benchmark authoring | 0 | ~50 | **~£1.50** |
| 2 — retrieval + scope | 0 | 0 | **£0.00** |
| 3 — mode study (Phase 1) | ~190 | ~317 | ~£4.00 |
| 3 — mode study (Phase 2) | ~180 | ~180 | ~£2.30 |
| 4 — vision ingestion pass | 273 (vision) | 0 | **~£0.15** (measured) |
| 4 — re-measure Stages 2–3 | ~370 | ~500 | ~£6.30 |
| **Total, both arms** | **~1,180** | **~1,050** | **≈ £14.30** |

Roughly £6 for the baseline arm alone if you want to stop after Stage 3.
Anthropic dominates: generation on a paid Gemini key is under £0.50 of the
total. Wall clock for the whole programme is a few hours of compute plus your
review time in Stage 1, not the seven days the free tier would have cost.

**Optional additions**, if the budget allows:
- Raise Phase 2 to 30 questions per mode (+~£3) — the only change that would
  lift the teaching-quality metrics out of "underpowered".
- Run the three student personas rather than one (+~£4) — turns "does Socratic
  help?" into "who does Socratic help?", which is a better research question.
- Repeat the whole mode study 3× for mean ± SD (×3 on Stage 3) — LLM calls are
  not reproducible, and single-run differences between modes are currently
  indistinguishable from noise.

---

## 4. Risks to the validity of the result

| Risk | Mitigation |
|---|---|
| Ground truth is wrong, so every retrieval metric is wrong | Human review of all 90 items in Stage 1. Non-negotiable. |
| Chunks are too small for meaningful retrieval (mean ~32 words) | Measured in Stage 0. If retrieval is poor in Stage 2, a chunking ablation (merge N consecutive slides per chunk) is a cheaper intervention than Stage 4 and should be tried first. |
| The judge and the benchmark author are the same model, so the judge grades questions it wrote | Author and judge with different prompts and separate calls; better, have the human review in Stage 1 rewrite anything that reads as leading. Note the shared-model caveat in `CV_METRICS.md`. |
| The simulated student is not a real student | Stated as a limitation. Phase 2 measures tutoring behaviour under a plausible student, not learning outcomes. Only human participants would fix this. |
| n is still small per category | Report aggregate in-scope metrics as headline (n = 60) and per-category as indicative, with the existing `underpowered` flag. |

---

## 5. What I need from you before starting

1. **Paid Gemini key** on the project, or confirmation to keep generation on the
   free tier (which turns Stage 3 into a week rather than an hour).
2. **A decision on Stage 4.** The intervention is built and costs ~£0.15 to
   apply; what costs money is *measuring both arms* (~£5 to re-run Stages 2–3
   against the rebuilt index). Without that second measurement the improvement
   is real but unquantified, which is the difference between "we measured a
   tutor" and "we found what slide-based corpora need from ingestion".
3. **An hour for benchmark review** after Stage 1 drafts the questions.
4. **Confirmation of the module's scope boundary** for the `oos_adjacent`
   category: are Kubernetes, serverless and service meshes out of scope for this
   module, or covered in lectures not uploaded here? Getting this wrong makes
   the refusal metrics meaningless.
