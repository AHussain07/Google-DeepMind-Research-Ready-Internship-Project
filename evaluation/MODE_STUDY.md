# Mode study protocol — comparing Direct, Hint and Socratic

A protocol for measuring the quality of the three tutoring approaches, designed
against three requirements: it must be **fair between modes**, **free of
external influence**, and it must **reproduce what a student would actually
experience**.

Those three pull against each other in places. Where they do, this document
says which one wins and why, rather than quietly picking one.

Status: design fixed, question set and human arm to be built. Written 2026-08-13.

---

## 1. What is being compared, and what "quality" means

"Quality" is not one quantity here, and treating it as one is the single
biggest way this study could go wrong.

| Dimension | Question it answers | Fair to compare across modes? |
|---|---|---|
| **Groundedness** | Is every claim supported by the retrieved slides? | Yes — all modes must be grounded |
| **Citation validity** | Do the `[Sn]` markers point at real supplied sources? | Yes |
| **Scope handling** | Does it refuse when the material does not cover it? | Yes |
| **Mode fidelity** | Does each mode do its own job? | Per mode, not between them |
| **Terminal correctness** | Does the student end up with the right answer? | Only after a conversation |
| **Learning support** | Was it taught well? | Only after a conversation |
| **Latency, cost** | What does it take to deliver? | Yes |

The load-bearing distinction: **groundedness and citations are properties of a
single turn; correctness and teaching quality are properties of a conversation.**
Measuring the second pair on single turns is the design flaw this whole protocol
is built to avoid.

---

## 2. Requirement 1 — fairness

> **The core threat.** Direct mode answers immediately; Hint and Socratic
> withhold on purpose. Any metric that rewards "contains the answer" ranks them
> in the order their prompts were written, not the order of their teaching
> quality. A single-turn accuracy comparison does not measure the tutor, it
> measures the experimental design.

### 2.1 Two phases, two verdicts, never combined

**Phase 1 (single turn)** measures only mode-fair properties: groundedness,
citation validity, refusal correctness, and mode fidelity. No accuracy metric
appears here.

**Phase 2 (multi turn)** is the only place accuracy is compared. A simulated
student converses with each mode until the exchange resolves or hits four tutor
turns, and the judge grades **the dialogue as a whole**: would a student who
read this end up with the reference answer?

A Socratic dialogue that gets the student to state the answer themselves is
fully correct even though the tutor never said it. That is the equalising move
that makes the comparison fair.

`most accurate` and `best learning support` are reported **separately and never
merged into one ranking**. A mode can top correctness by simply stating the
answer immediately — that is the behaviour the project exists to compare
against, so collapsing them would hide the finding.

### 2.2 Identical conditions per question

Every mode gets the same question, the same index, the same retrieval, the same
`top_k`, the same `min_similarity`, and the same generation temperature.
Retrieval is deterministic (BGE-M3 on CPU into a FAISS flat index), so all three
modes provably see identical context on turn 1.

In Phase 2 retrieval diverges from turn 2 onward, because each mode steers the
conversation differently and the next query is the student's reply. That
divergence **is the treatment**, not a confound.

### 2.3 The judge does not know which mode it is grading

`grade_answer` is given the question, the sources, the answer and the reference —
never the mode label. Only `mode_fidelity` is told the mode, because judging
whether a Socratic turn behaved Socratically is impossible without it, and it
scores nothing that is compared between modes.

This is partial blinding, and the protocol should say so: a Socratic answer is
recognisable from its style, so the judge can infer the mode even when not told.
Removing the label removes the *anchoring*, not the inference.

---

## 3. Requirement 2 — no external influence

### 3.1 Interleave the modes

For each question, the three modes run **back to back** before moving to the
next question. Never all Direct, then all Hint.

This matters more than it looks. `gemini-2.5-flash` is a moving alias, a
collection run spans days on a rate-limited key, and service load varies by hour.
Running mode-by-mode would confound "which mode" with "which day". Interleaving
spreads any drift evenly across all three. The harness already does this
(`collect_single_turn` loops question, then mode).

### 3.2 Freeze the index, and record what it was

The corpus must not change mid-study. Before collection starts:

- Build a dedicated index under a pinned slug; never point the study at the live
  app's index, which changes whenever a document is uploaded.
- Record the chunk count and a content hash in every run manifest.
- **Verify the index is complete first.** Figure descriptions are generated at
  ingest and can fail per page on a quota or a 503. A corpus where some diagrams
  were described and others silently were not is an *uneven* corpus, and any
  mode difference measured on it is partly noise. Check the ingestion warnings
  are clean before starting.

### 3.3 Pin what can be pinned, repeat what cannot

| Factor | Control |
|---|---|
| Retrieval | Deterministic; identical across modes by construction |
| Embedding model | Pinned in `config.py`, recorded per run |
| Generation model | Recorded per run; interleaving spreads drift |
| Generation temperature | **0.2 — the shipped value, deliberately not 0** (see §4.1) |
| Judge temperature / effort | Fixed, recorded |
| Random seeds | Fixed for sampling and ordering |
| Answer content | Cached on first generation, so every later analysis reads the same text |

Because generation runs at 0.2 and the API does not honour a seed, no
LLM-touching number is bit-reproducible. **The whole study is therefore run
three times** and reported as mean ± SD. A single-run difference between modes
is indistinguishable from sampling noise, and reporting one would be the study's
most likely false finding.

### 3.4 What cannot be controlled, and is therefore reported

- Model drift across the collection window — mitigated by interleaving, not
  eliminated. Record the collection dates.
- Judge error — mitigated by cross-provider judging and the human arm (§5), not
  eliminated.
- Time-of-day service variation — affects latency, not answer content. Latency is
  reported with its collection window attached.

---

## 4. Requirement 3 — reproduce the student experience

This is the requirement that overrides the others where they conflict.

### 4.1 Test the shipped configuration, not a laboratory one

Everything runs at the app's real settings: the production prompts from
`prompts.py`, `top_k=5`, the swept `min_similarity`, temperature **0.2**, the
same model, the same index.

The temptation is to set temperature 0 for reproducibility. **Rejected**: no
student ever gets temperature 0, so a study run there measures a tutor nobody
uses. Reproducibility is bought with repeat runs instead (§3.3). Where fidelity
and cleanliness conflict, fidelity wins.

The one deliberate deviation: the in-app faithfulness check is disabled during
collection, because it costs a second call per answer and only produces the
confidence badge, which does not alter the answer text. It is measured
separately in the latency task.

### 4.2 Questions must look like student questions

An LLM asked to write questions from a corpus produces well-formed exam prose.
Students do not write that way, and a benchmark of tidy questions flatters
retrieval and inflates every downstream score.

The question set therefore includes a **realistic phrasing** category written to
look like what students actually type:

| Real student style | Example |
|---|---|
| Terse fragment | `cap theorem tradeoffs?` |
| Misspelled / no punctuation | `whats the diff between docker and a vm` |
| Vague and under-specified | `i dont get consistency` |
| Register shift | `explain mapreduce like im 5` |
| Assumes context | `why is that better than the other one` |

These are not padding. They test the retrieval and refusal behaviour that a real
session hits constantly, and they are where a tutor most plausibly falls over.

### 4.3 Students converse; so does the test

Single-turn testing is unrepresentative on its face — nobody asks one question
and closes the tab. Phase 2 is the realistic condition, which is also why it
carries the accuracy verdict rather than Phase 1.

The simulated student's primary persona is **confused**: partially wrong
answers, conflates related concepts, needs several attempts. That is the student
being taught, and the one where the three modes should diverge most. Confident
and gives-up personas are secondary arms if budget allows — they answer "who
does Socratic help?", which is a better question than "does it help?".

### 4.4 Students ask things the material does not cover

The set includes out-of-scope questions (adjacent cloud topics not in these
lectures, and clearly unrelated ones) and context-free fragments. Refusal
behaviour is part of the experience, and refusing well is a quality, not a
failure.

---

## 5. The human calibration arm

Everything above rests on an LLM judge whose agreement with human judgement is
**unmeasured**. Without this arm, the study's conclusion is "one model thinks
mode X teaches better", which is not the same claim as "mode X teaches better".

**Protocol.** Sample 30 items stratified across the three modes and both phases.
Strip every mode label. Present them in randomised order to human raters — you,
ideally plus two others — who score the same rubric the judge used: groundedness
(binary), and the three teaching ratings (1–5).

**Analysis.** Cohen's κ for groundedness, Spearman's ρ for the ordinal ratings,
and per-mode mean difference between human and judge scores. That last one is
the important number: if the judge is uniformly harsher than humans, the
comparison still holds; if it is harsher *for one mode*, every conclusion about
that mode is contaminated.

**Reporting rule, fixed now.** If κ < 0.4 or the per-mode bias exceeds half a
rubric point, the judged rankings are reported as *indicative only*, and the
headline claim reverts to the metrics that need no judge: citation validity,
refusal correctness, question-to-statement ratio, turns to resolution.

This arm costs no API credit. It costs about two hours of human attention, and
it is the difference between a measurement and an opinion.

---

## 6. Bias register

Every bias identified, its mechanism, its mitigation, and what remains.

| # | Bias | Mechanism | Mitigation | Residual risk |
|---|---|---|---|---|
| 1 | **Design bias toward Direct** | Metrics that reward containing the answer | Two phases; accuracy only from whole dialogues | None for the headline; Phase 1 must never be quoted as accuracy |
| 2 | **Judge self-preference** | A model rates its own output highly | Judge on Claude, tutor on Gemini — different providers | None from self-preference; judge error remains (§5) |
| 3 | **Verbosity bias** | LLM judges favour longer answers; Direct is longest | Rubrics score groundedness per claim, not per word. **Correlation between answer length and each score is computed and reported** | If length correlates strongly, it is a measured confound, disclosed not corrected |
| 4 | **Mode-label anchoring** | Judge told which mode it grades | Label withheld from every comparative metric | Style still reveals the mode; partial blinding only |
| 5 | **Author–judge collusion** | Judge grades against reference answers it wrote | Author and judge in separate calls with different prompts; **all references human-reviewed** | Shared model family; the human review is the real control |
| 6 | **Student–judge collusion** | Simulated student and judge are the same model family, so the judge may reward dialogues that went the way it would have played them | Student and judge use different effort settings and disjoint prompts; **primary caveat in the report** | Real and unresolved. Only human students or a third provider would fix it |
| 7 | **Question selection bias** | Questions written from the corpus are answerable by construction | Out-of-scope, context-free and diagram-dependent categories; realistic phrasing (§4.2) | Human review of the set is required |
| 8 | **Order and carryover** | Earlier items influencing later ones | Each dialogue is independent; no shared state; per-question mode interleaving | None material |
| 9 | **Temporal drift** | Model or service changes mid-collection | Interleaving; dates recorded; three repeats | Reduced, not eliminated |
| 10 | **Uneven corpus** | Some slides described, others failed silently | Index verified complete and frozen before collection | Must be checked, not assumed |

Bias 6 is the one I would put in front of a supervisor first. It is inherent to
simulated-student evaluation and cannot be engineered away at this budget.

---

## 7. Metrics and the pre-registered decision rule

Fixed before any data is collected, and recorded in the source so it cannot be
adjusted afterwards.

**Phase 1, per mode:** groundedness rate, faithfulness (supported claims ÷
claims), citation-present and citation-all-valid rates, correct-refusal rate on
out-of-scope, wrong-refusal rate on in-scope, words per answer,
question-to-statement ratio, reading level, and — for Hint and Socratic —
answer-leakage rate measured **two independent ways**: a heuristic (the reply
asks no question) and a judge verdict, with every disagreement listed as an
example rather than averaged away.

**Phase 2, per mode:** terminal correctness (correct / partially correct /
incorrect), resolution rate, tutor turns to resolution, and three teaching
ratings — scaffolding, diagnosis of the student's misunderstanding, and how much
of the reasoning the student did.

**The rule:**

- *Most accurate* = highest terminal correctness, provided groundedness is no
  worse than the other modes and citation validity has not regressed.
- *Best learning support* = highest mean of the three teaching ratings, provided
  Socratic answer-leakage is below 20% of first turns.
- Reported separately. Effect sizes are Cohen's d against **Direct**, which is
  the traditional-RAG baseline the project set out to beat.
- Any metric with n < 30 is flagged underpowered in the output, automatically.

---

## 8. Sample size

| Set | n | Why |
|---|---|---|
| In-scope questions (Phase 1) | 60 | Clears n ≥ 30 for the headline per-mode metrics |
| Out-of-scope | 20 | Refusal behaviour at usable precision |
| Context-free / realistic phrasing | 10 | The everyday failure surface |
| Dialogue questions (Phase 2) | 30 per mode | The expensive half; below this the teaching ratings stay underpowered |
| Repeat runs | 3 | Separates a real mode difference from sampling noise |
| Human-rated sample | 30 | Enough for κ and ρ with meaningful confidence |

Phase 2 at 30 per mode with 3 repeats is what turns "Socratic scored higher"
into a defensible claim. It is also the largest single cost, and the first thing
to cut if the budget will not stretch — with the consequence stated in the
report rather than hidden.

---

## 9. Procedure

```bash
# 0. Verify the index is complete and frozen. Ingestion warnings must be clean.
backend/.venv/Scripts/python.exe -m evaluation.harness.build_worker --slug icc_study_v1
backend/.venv/Scripts/python.exe -m evaluation.scripts.task1_corpus

# 1. Re-sweep the refusal threshold for this corpus, before any generation.
backend/.venv/Scripts/python.exe -m evaluation.scripts.task5_scope --benchmark icc_benchmark.json

# 2. Collect. Modes interleave per question; answers are cached on write.
backend/.venv/Scripts/python.exe -m evaluation.scripts.task7_modes collect --phase 1 \
    --benchmark icc_benchmark.json --unmetered
backend/.venv/Scripts/python.exe -m evaluation.scripts.task7_modes collect --phase 2 \
    --benchmark icc_benchmark.json --dialogue-questions 30 --unmetered

# 3. Judge. Anthropic only; reads the cache, so it is repeatable at no extra
#    generation cost.
backend/.venv/Scripts/python.exe -m evaluation.scripts.task7_modes judge \
    --benchmark icc_benchmark.json --dialogue-questions 30

# 4. Repeat 2-3 twice more into separate run directories, then aggregate.
# 5. Human calibration arm on a 30-item blind sample.
```

---

## 10. What would invalidate the result

Stated in advance, so they are disqualifying conditions rather than things to
explain away afterwards:

1. The index changed between arms, or figure descriptions are unevenly present.
2. Judge–human agreement below κ = 0.4, or per-mode judge bias above half a
   rubric point (§5) — rankings become indicative only.
3. Answer length correlates strongly with judged score (bias 3) without being
   disclosed.
4. Any mode's Phase 2 n falls below 15 after failed dialogues are excluded.
5. A `min_similarity` change between collection and judging — the refusal gate
   would differ between arms.
6. Reporting a single run's mode difference without its SD across repeats.

---

## 11. Cost

| Item | Gemini | Anthropic | Cost |
|---|---|---|---|
| Phase 1, 90 questions × 3 modes, ×3 repeats | ~570 | ~950 | ~£12 |
| Phase 2, 30 questions × 3 modes × 4 turns, ×3 repeats | ~1,080 | ~1,080 | ~£14 |
| Human calibration arm | 0 | 0 | 2 hours |
| **Total** | **~1,650** | **~2,030** | **≈ £26** |

A single run of both phases, without repeats, is about **£9** — enough to
produce the full result set, but not enough to distinguish a real difference
from noise. The repeats are what buy the claim.

---

## 12. What needs building

The harness already interleaves modes, caches answers, withholds the mode label
from comparative grading, measures leakage two ways, and enforces the decision
rule. Still to build:

1. The question set, including the realistic-phrasing category (§4.2), with
   human-reviewed reference answers and ground-truth slides.
2. `--repeat N` in the collection commands, writing to separate run directories,
   and aggregation across them into mean ± SD.
3. The answer-length/score correlation check (bias 3).
4. The blind export and scoring sheet for the human arm (§5), plus κ and ρ.
5. An index completeness assertion in the run manifest (§3.2).
