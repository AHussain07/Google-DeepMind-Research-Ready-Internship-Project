# How this project evaluates itself

This document explains the approach taken to measuring the tutor's quality, and
the reasoning behind it. It is written to be read on its own, without the code
open.

It replaces the previous version of this document. Section 3 records what
changed and why, so the revision is auditable rather than silent.

For the operational detail, see [evaluation/MODE_STUDY.md](../evaluation/MODE_STUDY.md),
which is the protocol; [evaluation/PLAN.md](../evaluation/PLAN.md), which is the
staged delivery plan; and [evaluation/README.md](../evaluation/README.md), which
is the runbook.

---

## 1. What is being evaluated

The tutor answers questions from a student's own uploaded lecture material, in
three teaching modes:

- **Direct** answers the question immediately and completely.
- **Hint based** gives at most two hints and leaves the final step to the
  student.
- **Socratic** asks guiding questions and withholds the explanation until the
  student has attempted it.

All three are grounded in the same retrieved slides and cite the same sources.
The question the evaluation exists to answer is whether the pedagogical layer is
worth having.

That maps onto the project's research questions. RQ1 asks whether the tutor can
answer reliably from internal material alone. RQ2 asks whether guided modes
improve learning support over direct answers. RQ3 asks how faithful the model
stays to the retrieved content. RQ4 asks what the common failure modes are.

RQ2 is stated carefully throughout this document. No human learner is involved,
so the study cannot measure learning. It measures **transfer in a simulated
learner**, which is a proxy, and every claim about RQ2 is worded at that level.

---

## 2. The problem at the centre of the design

The obvious experiment is to ask each mode the same set of questions and score
the answers for accuracy. That experiment is invalid, and understanding why
determines everything else.

Hint and Socratic modes withhold the answer deliberately. It is what their
prompts instruct them to do. So any metric that rewards an answer for containing
the correct information will rank the three modes in the order their prompts were
written, not in the order of their teaching quality. A single turn accuracy
comparison does not measure the tutor. It measures the experimental design.

The same trap catches several intuitive metrics. Answer completeness, response
length, and "did the reply state the correct fact" all reward the mode that was
told to give the answer away, and penalise the modes that were told not to.

Three further versions of the same trap were found in the previous design and
are closed here:

- **Groundedness scored per claim** rewards the mode that makes fewest claims.
  Socratic asserts little, so it scores well by saying nothing.
- **Prose reference answers** shown to the judge reintroduce surface matching.
  A dialogue that reaches the concept in the student's own words scores below a
  Direct answer that echoes the reference.
- **Turns to resolution** is close to a restatement of the prompts. It is a cost
  measure, not a quality measure, and carries no verdict.

The evaluation is therefore built around a single distinction:

> Groundedness and citation quality are properties of one reply.
> Understanding is a property of what the student can do afterwards.

---

## 3. What this revision changes, and why

| Change | Reason |
|---|---|
| Primary outcome is a **transfer probe delta**, not terminal correctness inside the dialogue | A capable simulated student can answer a Socratic prompt from its own knowledge. Terminal correctness credits the tutor for the student's parametric knowledge, and only the guided modes benefit |
| **Cold baseline** added: the student attempts the probe with no tutor at all | Turns the outcome into a delta rather than an absolute, and identifies questions where the student already knew the answer |
| **Placebo tutor arm** added on a subset | If a content free "and then?" tutor scores like real Socratic, the instrument is measuring the student, not the teaching |
| Prose reference answers replaced by **proposition checklists** | Removes surface matching, makes coverage mode neutral, and makes grading cheap enough for a small judge model |
| Groundedness reported as **unsupported claims per reply**, with claim count alongside | A mode can no longer pass the gate by asserting nothing |
| Turn cap raised to six, with **truncation treated as censored** and its rate reported per mode | Four turns censors Socratic asymmetrically and scores a slow success as a failure |
| Analysis is **paired by question**, pre-specified, with an effect size and a stated minimum detectable effect | Three repeat runs gave a variance estimate from three numbers. Pairing across questions is a better estimate and costs nothing |
| Repeats cut from three to two, and relabelled a **stability check** | The variance that matters is between questions, not between runs |
| Deterministic metrics separated into a **judge free tier** | These carry the fallback headline if calibration fails, and they cost nothing |
| **Two tier judge**: small model for mechanical checks, strong model for pedagogy, with agreement measured between them | Most judged volume is binary and does not need the expensive model |
| Refusals **split by cause**: similarity gate versus model behaviour | The 0.48 threshold is already known to be mis-tuned. Without the split the finding is unactionable |
| Cost: about **£26 to under £10** for the full protocol | Batching, caching, a smaller judge and fewer repeats. Section 15 |

---

## 4. Three tiers of measurement

**Tier 0 is deterministic and costs nothing.** It is computed in code from the
run artefacts, with no model in the loop:

- citation validity: every source marker resolves to a chunk that exists in the
  frozen index
- citation precision: the cited chunk was actually in the retrieved set
- refusal behaviour, split into refusals caused by the similarity gate firing
  and refusals produced by the model despite passing the gate
- claims per reply, and answer length in tokens
- tutor turns, and the rate at which dialogues hit the turn cap
- retrieval identity across modes on turn one, verified by chunk id
- index integrity: size, content hash, and completeness of figure descriptions

Tier 0 is the study's floor. If the judge fails calibration, these are the
results that stand.

**Tier 1 is per reply and judged by a small model.** Groundedness, scored claim
by claim, returning the count of claims and the count that no retrieved chunk
supports. Mode fidelity, scored per mode on a sample and never compared between
modes. Both are short, structured, near binary judgements, which is why they do
not need the expensive model.

**Tier 2 is per dialogue and judged by the strong model.** Proposition coverage
and the four teaching ratings. This is where the verdicts come from.

---

## 5. The primary outcome

For each question the study runs, in this order:

1. **Cold baseline.** The simulated student attempts a *transfer probe*, a
   different question that requires the same concept, with no tutor and no
   access to the slides. Graded against the probe's proposition checklist.
2. **Dialogue.** The student converses with the mode under test until the
   exchange resolves or reaches six tutor turns.
3. **Post probe.** The same student, carrying the dialogue but not the slides,
   attempts the transfer probe. Graded against the same checklist.

The primary outcome is **probe delta**: post probe coverage minus cold baseline
coverage, per question, per mode. It is paired by construction, since the same
question and the same probe are used for all three modes.

Two consequences are deliberate. A question whose cold baseline is already at
full coverage carries no information about tutoring; those questions are
excluded from the primary analysis and their count is reported, because a high
exclusion rate is itself a finding about the question set. And a Socratic
dialogue that leads the student to state the concept counts only if the student
can still use it on a different question afterwards, which is the claim the
project actually wants to make.

**Coverage inside the dialogue** is reported as a secondary outcome, with the
attribution recorded: for each proposition, whether it was stated by the tutor,
stated by the student unprompted, or elicited from the student by the tutor.
Those three are never summed into one number.

---

## 6. Proposition checklists

Each question has three to six propositions, written as short factual claims
that a correct understanding must contain, plus the ground truth slide
references. They are authored from the corpus and then reviewed by a human, not
trusted as generated.

The judge marks each proposition present or absent and must quote the span of
the transcript that supports a "present" mark. Unquotable marks are treated as
absent. This is what allows the small model to do the grading: the task is
extraction against a fixed list, not holistic assessment.

Prose reference answers are removed entirely. They existed to anchor the judge
and their anchoring was the problem.

---

## 7. Controlling the simulated student

The student is a model, because real students are out of scope at this budget.
The persona is a confused first year: partially correct answers, concepts
conflated with neighbours, several attempts before understanding arrives.

The student runs on a smaller model than the judge. This is cheaper, it is
closer to the persona than a frontier model pretending to be confused, and it
reduces the volume of judge family text in the transcript.

Three controls sit around it:

**The cold baseline** quantifies what the student already knew. Without it,
every guided mode's score includes the student's own knowledge.

**The placebo arm** runs ten questions against a tutor whose replies are content
free prompts ("what do you think?", "and then?"), with retrieval and citation
intact. Its probe delta is reported next to real Socratic. If the two are not
distinguishable, the pedagogical measurements do not support any claim about
teaching, and the study says so.

**Student token share** is reported per mode, because it rises from Direct to
Hint to Socratic. The judge's exposure to its own model family is therefore
uneven across arms, which is worse than a uniform bias and needs to be visible.

---

## 8. Who does the judging

**The judge runs on a different provider from the tutor.** The tutor generates
on Gemini; the judge runs on Claude. A model rates its own output more
favourably than a third party does, and an earlier version of this suite judged
Gemini output with Gemini.

**Two judge tiers, with agreement measured.** The small model grades Tier 1 and
proposition coverage. The strong model grades the teaching ratings. Twenty per
cent of the small model's items are re-graded by the strong model, and agreement
is reported. If agreement is weak on any metric, that metric is escalated to the
strong model for the whole set and the cost is absorbed.

**The judge is not told which mode it is grading**, except for the mode fidelity
check, which is meaningless without it and is never compared between modes. On a
sample the judge is additionally asked to guess the mode, and its accuracy is
published. Blinding here is partial and the number says how partial.

**Every judgement is schema validated**, with the reasoning field declared
before its score field, so constrained decoding produces the justification
before the number.

---

## 9. Holding everything else constant

**All three modes see identical retrieval on turn one**, verified by chunk id
rather than assumed. From turn two retrieval diverges because each mode steers
the conversation differently. That divergence is the treatment.

**Modes are interleaved, and their order within each question block is
randomised and recorded.** Batching by mode would confound mode with day on a
rate limited key against a moving model identifier. A fixed order within the
block leaves a smaller version of the same problem.

**The index is frozen**, dedicated to the study, pinned by name, with size and
content hash in every run manifest, and verified for complete figure
descriptions before collection starts.

**Every generation is cached to disk** as it is produced, keyed by question,
mode, turn and run. Re-judging never re-generates, and an interrupted collection
resumes.

---

## 10. Fidelity to the shipped system

This requirement overrides the others where they conflict.

**The shipped configuration is tested**: the same prompts, chunk count,
similarity threshold, model and temperature. Setting temperature to zero would
make the study reproducible and is rejected, because no student is served at
temperature zero.

The 0.48 similarity threshold is known to be mis-tuned, and it is still the one
tested. The study reports what the shipped tutor does, and Tier 0's split of
refusals by cause is what turns that into an actionable finding rather than a
complaint.

**The questions are written the way students write them**: terse fragments,
missing punctuation, spelling mistakes, vague requests, and questions assuming
context the tutor does not have.

**The test converses**, and **it asks things the material does not cover**:
adjacent topics, unrelated topics, and context free fragments. Refusing well is
measured as a quality.

One caveat is recorded on that last category. The system has no clarification
path, so Socratic mode will handle ambiguous and context free questions better
purely because its prompt makes it ask questions. That advantage is structural,
not pedagogical, and results on that category are reported separately and
excluded from the teaching verdict.

---

## 11. The statistical plan, fixed before collection

- **Unit of analysis** is the question, not the reply. Sixty questions in Phase
  A, of which twenty four stratified across categories go to Phase B.
- **Primary analysis** is paired across modes on the same question: Friedman
  across the three modes on probe delta, then Wilcoxon signed rank for the
  pairwise comparisons, with Holm correction across the three pairs.
- **Effect sizes with bootstrap confidence intervals are reported for every
  comparison**, and no comparison is reported as a p value alone.
- **The minimum detectable effect is computed by simulation from a six question
  pilot before collection**, and published in the results whatever the outcome.
  Twenty four paired triples will only detect a large effect, and the write up
  says so rather than discovering it afterwards.
- **Two runs**, described as a stability check rather than a variance estimate.
  Two numbers do not estimate a variance. The variance that carries the
  inference is between questions, from the paired design, within a run. If the
  two runs disagree on the ranking, the ranking is reported as unstable.
- **Everything not named above is exploratory** and labelled as such.

**Two verdicts, never merged**, as before:

- **Most accurate**, from probe delta, conditional on the mode's unsupported
  claims per reply being no worse than the others and its citation validity not
  having regressed.
- **Best learning support**, from the mean of the teaching ratings, conditional
  on Socratic answer leakage staying below a stated ceiling.

Both conditions and the ceiling are fixed in the source code before any data is
collected.

---

## 12. Calibrating the judge against people

Without this, the conclusion is "one model thinks this mode teaches better",
which is a different claim from "this mode teaches better".

Ninety items are sampled across the three modes and both phases, stripped of
mode labels, shuffled, and scored by **two human raters** against the same
rubric the judge used. Thirty items were too few: at five items per cell, the
confidence interval on a per mode bias estimate is wider than the half point
threshold it is meant to gate, so the gate could never fire reliably.

**Human to human agreement is reported first**, as the ceiling. Judge to human
agreement is meaningless without it, because disagreement could equally be
rubric ambiguity.

Agreement is measured with Cohen's kappa for the binary judgements and
Spearman's rho for the ordinal ratings. The number that matters most is the per
mode difference between human and judge scores: a uniformly harsh judge still
ranks correctly, a judge harsh towards one mode contaminates every conclusion
about that mode.

The second rater should not be the study's author. Blinding to the mode label
does not blind the author to the hypothesis.

**The reporting rule is fixed in advance**: if agreement is weak, or if per mode
bias exceeds half a rubric point, the judged rankings are reported as indicative
only, and the headline reverts to Tier 0, which needs no judge at all.

This exercise costs no API credit. It costs about four hours of human attention
across two people.

---

## 13. Biases that remain

**Student and judge share a model family.** Reduced by running the student on a
smaller model and quantified by reporting student token share per mode, but not
removed. If a third provider is available at any cost, a ten question subset
re-run with a third party student and checked for rank stability would close it.
This remains the principal unresolved bias.

**Verbosity bias.** LLM judges favour longer answers and Direct produces the
longest. Length is reported per mode and included as a covariate rather than
only correlated, because a correlation between length and score cannot separate
bias from the possibility that longer answers were better. The sharper test,
scoring verbose and terse paraphrases of the same content, is listed as future
work.

**Partial blinding only**, now quantified by the mode guessing probe.

**The benchmark is written from the corpus**, so questions are answerable by
construction. Mitigated by the out of scope, context free and diagram dependent
categories, and by human review of propositions and slide references.

**The transfer probe is a proxy for learning in a simulated learner.** It is
closer to learning than transcript inspection, and it is still not learning.

---

## 14. What would invalidate the result

Stated in advance so they are disqualifying conditions rather than things to be
explained away afterwards.

1. The index changed between arms, or figure descriptions are unevenly present.
2. Judge and human agreement is weak, or per mode bias exceeds half a rubric
   point.
3. The placebo tutor's probe delta is not distinguishable from real Socratic.
4. More than a third of questions are excluded for cold baseline ceiling, which
   would mean the probe set is too easy for the simulated student to be informative.
5. Answer length predicts judged score after adjustment and this is not
   disclosed.
6. Any mode's Phase B sample falls below eighteen dialogues after failures.
7. The refusal threshold changed between collection and judging.
8. A ranking is reported without its effect size and confidence interval, or the
   two runs disagree on it and this is not stated.

---

## 15. What it costs, and where the cost went

The previous protocol cost about £26, most of it judging. This one is estimated
at **under £10 for the full protocol including both runs**, from four changes.

**Judged volume moved down a tier.** Citation validity, refusal correctness,
claim counts, turn counts and truncation rates are now computed in code. They
were judged before and they never needed to be.

**The remaining volume moved to a smaller model.** Proposition coverage and
groundedness are extraction against a fixed list, which a small model does well.
Only the teaching ratings and the twenty per cent agreement sample use the
strong model.

**Judging runs through the Message Batches API and prompt caching.** <cite index="3-1">The Batches API charges all usage at 50% of standard prices</cite>, and <cite index="5-1">cache read tokens cost 0.1 times the base input price, with these multipliers stacking with the Batch API discount</cite>. Judging is offline, so the 24 hour turnaround costs nothing that matters. The rubric, schema and retrieved sources are the large shared prefix and should carry the cache breakpoint; <cite index="3-1">because batches can take longer than five minutes, the one hour cache duration is the right choice here</cite>.

**Repeats dropped from three to two**, which removes a third of both generation
and judging while improving the variance estimate, because pairing across
questions replaces what the third run was doing badly.

Indicative per run call counts, to be multiplied by measured token counts rather
than trusted as a total:

| Stage | Calls | Model |
|---|---|---|
| Phase A generation | 180 | Gemini |
| Phase A groundedness | 180 | small, batched, cached |
| Phase B dialogue turns | up to 432 tutor and student | Gemini and small |
| Cold baselines and post probes | 96 | small |
| Probe grading | 96 | small, batched |
| Proposition coverage | 72 | small, batched |
| Teaching ratings | 72 | strong, batched |
| Agreement sample | 65 | strong, batched |
| Placebo arm | 10 dialogues and probes | small |

Confirm current rates at https://platform.claude.com/docs/en/about-claude/pricing
before quoting a figure in the write up, and record the actual spend in the run
manifest so the estimate can be checked against it.

One non monetary cost is worth stating. The free generation tier allows twenty
requests per day, and this protocol needs roughly six hundred tutor generations
per run, which is about a month of collection per run. Paid generation on Flash
is a small fraction of the judging cost and removes that wait. If the calendar
matters more than a few pounds, pay for generation.

---

## 16. Where everything lives

| What | Where |
|---|---|
| This explanation | `docs/EVALUATION_APPROACH.md` |
| The full protocol, bias register and sample sizes | `evaluation/MODE_STUDY.md` |
| The staged delivery plan and its costs | `evaluation/PLAN.md` |
| How to run the suite | `evaluation/README.md` |
| Proposition checklists and transfer probes | `evaluation/data/propositions/` |
| Deterministic Tier 0 metrics | `evaluation/harness/tier0.py` |
| The judges, rubrics and schemas | `evaluation/harness/judge.py`, `quality_metrics.py`, `pedagogy.py` |
| The study, with the decision rule in its opening comment | `evaluation/scripts/task7_modes.py` |
| The statistical plan, fixed before collection | `evaluation/analysis/plan.py` |
| Results, with every metric rated for defensibility | `evaluation/results/REPORT.md` and `CV_METRICS.md` |
| The tutor's behaviour rules and how each is measured | `docs/INSTRUCTOR_MANUAL.md` |
