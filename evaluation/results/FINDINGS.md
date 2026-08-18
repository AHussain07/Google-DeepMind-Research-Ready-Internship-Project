# Which tutoring mode works best: results

A full evaluation of the three tutoring modes against the Internet and Cloud
Computing corpus, run on 13 August 2026.

Everything here comes from one command each of collect, judge and analyse.
The raw data is in `evaluation/results/mode_study/r1/`.

---

## The short version

**Socratic and Hint teach substantially better than Direct. Nobody is more
accurate than anybody else, as far as this study can tell.**

| | Direct | Hint | Socratic | Placebo |
|---|---|---|---|---|
| Teaching quality (1 to 5) | 2.23 | **3.84** | **3.94** | 1.79 |
| Words per reply | 258 | 73 | 42 | 3 |
| Factual claims per reply | 9.4 | 0.2 | 0.2 | 0 |
| Unsupported claims per reply | 0.48 | 0.00 | 0.04 | 0 |
| Replies carrying a citation | 87% | 63% | 58% | n/a |

The teaching difference is large and consistent. The accuracy difference could
not be measured, for a reason worth understanding, covered next.

Two things to hold on to before quoting any of this:

1. **No human has checked the judge.** The teaching scores come from one model
   grading another. The protocol requires two human raters to calibrate that,
   and that has not been done, so these rankings are indicative rather than
   established.
2. **This is one run.** Model outputs vary between runs, and a second run would
   say whether the ordering is stable.

---

## What was actually run

- **The corpus**: 10 lectures, 485 slides, indexed as 499 chunks with figure
  descriptions included. The index was frozen and hashed before collection, and
  the hash was checked again at the start of the run.
- **The questions**: 32, hand-written after reading the lectures. 20 with full
  proposition checklists and transfer probes, plus 4 written in realistic
  student shorthand, 6 out of scope, and 2 that make no sense without context.
- **Phase A**: every question answered once by each mode, 96 replies.
- **Phase B**: 20 questions taken through a 6 turn conversation with a simulated
  student, in each mode, 60 dialogues, plus 6 placebo dialogues.
- **Fairness controls**: modes interleaved per question in a randomised order,
  identical retrieval verified by chunk identity (it held for every question),
  the judge never told which mode it was grading.

Collection took 21 minutes. Judging cost £2.27. Generation cost about £0.49.
**Total about £2.80.**

---

## The finding that broke the main measurement

The study's primary measure was a **transfer probe**: ask the simulated student
a different question needing the same concept, before and after tutoring, and
see how much the tutoring added.

It did not work, and the reason is interesting.

**The simulated student already knew the answers.** Average coverage on the cold
baseline, with no tutor and no slides, was **0.83**. Ten of the twenty questions
scored a perfect 1.0 before any tutoring at all.

The protocol says in advance that if more than a third of questions are excluded
for this reason, the measure is invalid. Half were excluded. So the primary
outcome is reported and then set aside:

| Mode | Probe gain | |
|---|---|---|
| Direct | +0.225 | |
| Socratic | +0.175 | |
| Hint | +0.150 | |

Friedman test p = 0.59. Every pairwise difference is smaller than the smallest
difference this design could reliably detect (0.119). In plain terms: **no
difference was found, and the study was not sensitive enough to find one even
if it existed.**

Why it happened is obvious in hindsight. CAP theorem, hypervisors, Amdahl's law
and replication are standard computing curriculum. Any competent language model
has them memorised. Asking such a model to play a confused student, then testing
whether tutoring taught it anything, measures almost nothing, because the
knowledge was already there.

**This is a real result about the method, not a failed experiment.** It says
that simulated-learner evaluation cannot measure teaching on standard curriculum
material. The fix is to probe things a model cannot already know: this module's
own idiosyncratic content, such as its FLEX, WARD and EquiLoad load balancing
algorithms, or its specific user-count bands per architecture tier.

---

## What did work: teaching quality

Every dialogue was rated on four separate things. This is where the modes
separate clearly.

| | Direct | Hint | Socratic | Placebo |
|---|---|---|---|---|
| Scaffolding: were the steps the right size | 1.40 | 3.60 | **3.85** | 1.00 |
| Diagnosis: did it spot this student's confusion | 2.30 | **3.50** | 3.30 | 1.00 |
| Student did the reasoning | 2.25 | 4.40 | **4.45** | 4.17 |
| Responsiveness: did it engage with what was said | 2.95 | 3.85 | **4.15** | 1.00 |
| **Mean** | **2.23** | **3.84** | **3.94** | **1.79** |

Three things stand out.

**The guided modes beat Direct by a wide margin**, about 1.6 points on a 5 point
scale, and they do it on every dimension. Direct's weakest score is scaffolding
at 1.40, which makes sense: a mode that answers in full on turn one has no steps
to sequence.

**Socratic and Hint are effectively tied.** 3.94 against 3.84 is well inside the
noise of a single run with 20 dialogues each. Do not read Socratic as the winner.

**The placebo check passed, and it caught something important.** The placebo
tutor replies with content-free prompts like "and then?". It scores 1.00 on
scaffolding, diagnosis and responsiveness, exactly as it should. But it scores
**4.17 on "student did the reasoning"**, almost matching Socratic's 4.45.

That single dimension does not measure teaching at all. It measures tutor
silence. Had the study used it alone as the pedagogy score, a tutor that says
nothing would have looked nearly as good as a real Socratic tutor. This is the
clearest argument in the whole run for rating several dimensions rather than one.

---

## Grounding: the modes carry very different risk

| | Direct | Hint | Socratic |
|---|---|---|---|
| Factual claims per reply | 9.35 | 0.17 | 0.21 |
| Unsupported claims per reply | 0.48 | 0.00 | 0.04 |
| Replies with any unsupported claim | 21.7% | 0.0% | 4.2% |

Direct makes roughly **fifty times more factual claims** than the guided modes,
and carries essentially all of the hallucination risk: about one reply in five
contains a claim the retrieved slides do not support.

This is exactly why the measure is claims counted rather than a pass or fail
rate. On a pass/fail measure Hint and Socratic would score a perfect 100%
grounded, and that would be a meaningless victory: they score well by barely
asserting anything. Direct is the only mode really making statements, so it is
the only mode that can really be wrong.

**Citations are the weak spot for the guided modes.** When a mode does cite, the
citation is always genuine: every cited document was in the retrieved set,
100% precision across all three modes. The problem is how often they cite at all.

- Direct: 87% of replies carry a citation
- Hint: 63%
- Socratic: 58%

So more than four in ten Socratic replies give the student a guiding question
with no pointer to the slide it came from. For a tool whose whole promise is
being able to trace answers back to the lecture material, that is a real gap.

---

## Refusals: the threshold is doing half its job

Out of scope questions, 8 per mode:

| | Gate refused | Model refused | Answered anyway |
|---|---|---|---|
| Direct | 50% | 0% | 50% |
| Hint | 50% | 25% | 25% |
| Socratic | 50% | 0% | 50% |

The similarity gate fires identically for all three modes, which is expected:
it runs before the model and does not know the mode.

It catches half of them. The two that get through are Kubernetes and Terraform,
which are genuinely adjacent cloud topics, plus the two context-free questions.
This traces to a measurement taken before the study began: **on this corpus the
in-scope and out-of-scope similarity scores overlap**, so no threshold cleanly
separates them. The lowest genuine question scores 0.495 and the highest
out-of-scope one scores 0.551.

The threshold was set to 0.48 as the value that never refuses a real question,
on the grounds that telling a student "that is not in your materials" when it is
does more harm than answering an adjacent question. Raising it to 0.56 would
catch all six out-of-scope questions but would start refusing three genuine ones,
including two written in realistic student shorthand.

Only Hint ever declines on its own judgement after seeing the material.

---

## How the conversations differ

| | Direct | Hint | Socratic | Placebo |
|---|---|---|---|---|
| Tutor words per dialogue | 1610 | 626 | 496 | 19 |
| Share of the conversation written by the student | 18% | 36% | 42% | 95% |

Direct writes more than three times as much as Socratic and leaves the student
contributing under a fifth of the exchange. That is the pedagogical difference
made visible in a number that needs no judge at all.

---

## Was the cheap judge good enough?

Most of the grading ran on a small, cheap model, with a fifth of it re-graded by
the expensive one to check.

**They agreed on 91.7% of 84 proposition judgements.** That supports the split,
and the split is what kept judging at £2.27 rather than roughly four times that.

---

## What this does not tell you

Stated plainly, because each one limits what can be claimed.

1. **No human calibration.** Two human raters were required and were not
   available. Everything judged is one model's opinion of another's work.
2. **One run.** No stability check.
3. **The primary outcome is void**, for the ceiling reason above. The teaching
   ratings are a secondary measure carrying the headline, which is not how it
   was meant to work.
4. **Ten eligible questions** for the primary measure and twenty dialogues per
   mode for the ratings. Small.
5. **The student and the judge come from the same model family.** A judge may
   reward dialogues that went the way it would have played them.
6. **Every dialogue ran the full six turns.** Resolution was not detected, so
   "turns to resolution" was not measured. The upside is that all modes had an
   identical turn budget, which removes turn count as a confound.
7. **The benchmark has had one review, by its author.** An independent check of
   the propositions and slide references is still outstanding. One error was
   found and fixed during that self-review, which suggests others may remain.
8. **The scope boundary was assumed, not confirmed.** Kubernetes, serverless,
   service meshes and Terraform were treated as out of scope on the basis that
   they do not appear in these ten lectures.

---

## What I would do next, in order

1. **Rewrite the transfer probes** to target content the model cannot already
   know: FLEX, WARD and EquiLoad, the module's user-count bands, its specific
   fault taxonomy. This is the one change that would make the primary outcome
   work, and it costs nothing but authoring time.
2. **Get a second human rater** and run the 90 item calibration. Until then, no
   judged number here should be quoted as established.
3. **Fix Socratic and Hint citation rates.** 58% is a grounding gap, and it is a
   prompt change rather than a research problem.
4. **Run it twice more** for a stability check, at about £3 a run.

---

## Verdict, with the caveats attached

**On teaching, the guided modes win clearly.** Socratic 3.94 and Hint 3.84
against Direct 2.23, on every dimension, with a placebo control that behaved as
it should. That is the project's central claim and this run supports it, subject
to human calibration.

**On accuracy, there is no evidence either way.** The measure designed to answer
it was invalidated by its own pre-registered condition. Direct scored highest on
probe gain, but the difference is well inside the noise, and the ordering should
not be reported as a result.

**On safety, Direct carries the risk and the guided modes carry the gap.** Direct
is the only mode that meaningfully asserts things, and about one reply in five
contains an unsupported claim. Socratic asserts almost nothing, but cites its
sources less than 60% of the time.
