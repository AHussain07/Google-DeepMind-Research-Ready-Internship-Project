# How this project evaluates itself

This document explains the approach taken to measuring the tutor's quality, and
the reasoning behind it. It is written to be read on its own, without the code
open.

It covers why the evaluation is shaped the way it is. For the operational
detail, see [evaluation/MODE_STUDY.md](../evaluation/MODE_STUDY.md), which is
the protocol; [evaluation/PLAN.md](../evaluation/PLAN.md), which is the staged
delivery plan; and [evaluation/README.md](../evaluation/README.md), which is the
runbook.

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
worth having: does guiding a student beat telling them, and by how much.

That maps onto the project's research questions. RQ1 asks whether the tutor can
answer reliably from internal material alone. RQ2 asks whether Socratic tutoring
improves learning support over direct answers. RQ3 asks how faithful the model
stays to the retrieved content. RQ4 asks what the common failure modes are.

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

The evaluation is therefore built around a single distinction:

> Groundedness and citation quality are properties of one reply.
> Correctness and teaching quality are properties of a whole conversation.

---

## 3. The two phase design

**Phase one** looks at a single reply per question, and measures only the things
all three modes owe equally:

- groundedness, meaning every claim traces back to the retrieved slides
- citation validity, meaning the source markers point at sources that exist
- refusal correctness, meaning the tutor declines when the material does not
  cover the question
- mode fidelity, meaning each mode actually does its own job

No accuracy metric appears in phase one. Mode fidelity is scored per mode and is
not compared between modes, because "did the Socratic reply behave
Socratically" has no meaning for the Direct mode.

**Phase two** is the only place accuracy is compared. A simulated student
converses with each mode until the exchange resolves or reaches four tutor
turns, and the judge grades the dialogue as a whole. The question it answers is
not "did this reply contain the answer" but "would a student who read this whole
exchange end up understanding the concept".

This is the equalising move. A Socratic dialogue that leads the student to state
the answer themselves counts as fully correct, even though the tutor never
stated it. Under a single turn comparison that same dialogue would have scored
zero.

Phase two also measures how the outcome was reached: how many tutor turns it
took, how well the help was sequenced, whether the tutor noticed what this
particular student had misunderstood, and how much of the reasoning the student
did rather than received.

---

## 4. Two verdicts, never merged

The study reports two separate conclusions:

- **Most accurate**, from terminal correctness in phase two, on condition that
  the mode's groundedness is no worse than the others and its citation validity
  has not regressed.
- **Best learning support**, from the mean of the three teaching ratings, on
  condition that Socratic answer leakage stays below a stated ceiling.

They are never combined into a single ranking. A mode can top the correctness
table by simply stating the answer immediately, and that is precisely the
behaviour the project set out to compare against. Collapsing the two verdicts
into one number would hide the finding rather than express it.

Both conditions and the ceiling are fixed in the source code before any data is
collected, so they cannot be adjusted afterwards to fit a result.

---

## 5. Who does the judging

Answers are graded by an LLM judge, because the volume rules out grading
everything by hand. Two choices matter.

**The judge runs on a different provider from the tutor.** The tutor generates
on Gemini; the judge runs on Claude. A model rates its own output more
favourably than a third party does, and an earlier version of this suite judged
Gemini's output with a different Gemini model. Same provider, same training
lineage, and every judged metric had to carry a shared bias caveat as a result.
Moving the judge to a different provider removes it.

**The judge is not told which mode it is grading.** The function that scores
groundedness, relevance and correctness receives the question, the sources, the
answer and the reference answer, and nothing else. Only the mode fidelity check
is told the mode, because judging whether a reply was Socratic is impossible
without knowing it was meant to be, and that check scores nothing that is
compared between modes.

This is partial blinding, and the protocol says so plainly. A Socratic answer is
recognisable from its style, so withholding the label removes the anchoring
effect, not the inference.

**Every judgement is schema validated.** Each verdict is returned as structured
output, with the reasoning field declared before its score field. Constrained
decoding follows the schema order, so the judge writes its justification first
and then commits to a number, rather than choosing a number and rationalising it
afterwards.

---

## 6. How the student is simulated, and what that costs in validity

Phase two needs someone to converse with. Real students would be ideal and are
out of scope at this budget, so the student is simulated by a model.

The primary persona is a confused first year: partially correct answers,
concepts conflated with neighbouring ones, several attempts needed before
understanding arrives. That is deliberately the student who is actually being
taught. A student who already understands is not being tutored, and one who
refuses to engage measures the mode's fallback rather than its teaching.

The simulated student runs on Claude rather than Gemini, so the tutor is never
playing both sides of a conversation it is being graded on.

The honest limitation is that the student and the judge come from the same model
family. A judge may reward dialogues that went the way it would have played them.
This cannot be engineered away at this budget, and it is recorded as the study's
principal unresolved bias rather than left implicit.

---

## 7. Controlling for everything that is not the tutor

A difference between modes only means something if the modes differed and
nothing else did.

**All three modes see identical retrieval.** Retrieval is deterministic: the
same question against the same index returns the same slides, so on the first
turn every mode reasons over exactly the same material. From the second turn
onwards retrieval diverges, because each mode steers the conversation
differently and the next query is the student's reply. That divergence is the
treatment, not a confound.

**Modes are interleaved, not batched.** For each question the three modes run
one after another before moving to the next question. Running all of one mode
and then all of another would confound "which mode" with "which day", and a
collection run spans days on a rate limited key, against a model identifier that
moves. Interleaving spreads any drift evenly across all three.

**The index is frozen and recorded.** The study runs against a dedicated index
under a pinned name, never the live application's, which changes whenever a
document is uploaded. Its size and content hash go into every run manifest. The
index must also be verified complete before collection starts: figure
descriptions are generated during ingestion and can fail per page, and a corpus
where some diagrams were transcribed and others silently were not is an uneven
corpus.

**What cannot be pinned is repeated.** Generation runs at the temperature the
application ships with, and the API does not honour a random seed, so no result
that touches the model is reproducible to the character. The study is therefore
run three times and reported as a mean with its standard deviation. A single
run's difference between modes cannot be distinguished from sampling noise, and
reporting one would be this study's most likely false finding.

---

## 8. Reproducing what a student would actually experience

This requirement overrides the others where they conflict.

**The shipped configuration is tested, not a laboratory one.** The same prompts,
the same number of retrieved chunks, the same similarity threshold, the same
model, the same temperature.

Setting the temperature to zero would make the study cleanly reproducible, and it
is rejected for that reason. No student is ever served at temperature zero, so a
study run there would describe a tutor nobody uses. Reproducibility is bought
with repeat runs instead. Where fidelity to the real system and experimental
cleanliness conflict, fidelity wins.

**The questions are written the way students write them.** A model asked to
generate questions from a corpus produces well formed examination prose.
Students do not write that way. A benchmark of tidy questions flatters retrieval
and inflates every score downstream, so the question set deliberately includes
terse fragments, missing punctuation, spelling mistakes, vague requests, and
questions that assume context the tutor does not have. Those are where a real
session most plausibly breaks.

**The test converses, because students converse.** Nobody asks one question and
closes the tab. Phase two is the realistic condition, which is also why it
carries the accuracy verdict rather than phase one.

**The test asks things the material does not cover.** Students do. The question
set includes topics adjacent to the module but absent from it, topics that are
plainly unrelated, and context free fragments. Refusing well is a quality, not a
failure, and it is measured as one.

---

## 9. Biases that remain

Every mitigation leaves something behind. The full register is in the protocol;
these are the ones that shape how the results should be read.

**Verbosity bias.** LLM judges are known to favour longer answers, and Direct
mode produces the longest. The rubrics score groundedness claim by claim rather
than by impression, and the correlation between answer length and score is
computed and published. If it is strong, that is a measured and disclosed
confound rather than one quietly corrected away.

**Partial blinding only.** The mode label is withheld, but style gives it away.

**Student and judge share a model family.** Described in section 6. The principal
unresolved bias.

**The benchmark is written from the corpus.** Questions authored from the
material are answerable by construction, which is why out of scope, context
free and diagram dependent categories exist, and why the reference answers and
ground truth slide references are reviewed by a human rather than trusted as
generated.

**The judge's agreement with human judgement is not yet known.** Addressed next.

---

## 10. Calibrating the judge against people

Everything above rests on a judge whose agreement with human opinion is
unmeasured. Without that measurement the study's conclusion is "one model thinks
this mode teaches better", which is not the same claim as "this mode teaches
better".

A calibration exercise closes the gap. Thirty items are sampled across the three
modes and both phases, stripped of any mode label, shuffled, and scored by
people against the same rubric the judge used. Agreement is then measured with
Cohen's kappa for the binary judgement and Spearman's rho for the ordinal
ratings.

The number that matters most is the per mode difference between human and judge
scores. A judge that is uniformly harsher than people still ranks the modes
correctly. A judge that is harsher towards one particular mode contaminates
every conclusion about that mode.

The reporting rule is fixed in advance: if agreement is weak, or if the per mode
bias exceeds half a rubric point, the judged rankings are reported as indicative
only and the headline reverts to the measurements that need no judge at all,
such as citation validity, refusal correctness and turns to resolution.

This exercise costs no API credit. It costs about two hours of human attention,
and it is the difference between a measurement and an opinion.

---

## 11. What would invalidate the result

Stated in advance so that they are disqualifying conditions rather than things
to be explained away afterwards.

1. The index changed between arms of the study, or figure descriptions are
   unevenly present across the corpus.
2. Judge and human agreement is weak, or the judge is measurably biased towards
   one mode.
3. Answer length correlates strongly with judged score and this is not
   disclosed.
4. Any mode's phase two sample falls below fifteen dialogues after failures are
   excluded.
5. The refusal threshold changed between collection and judging, so the two arms
   were gated differently.
6. A single run's difference between modes is reported without the standard
   deviation across repeats.

---

## 12. What it costs

Roughly twenty six pounds for the full protocol with three repeat runs, of which
the great majority is judging rather than generation. A single run of both
phases costs about nine pounds and produces the complete set of results, but not
the repeats needed to separate a real difference from noise.

The free tier of the generation API allows twenty requests per day, which is why
collection and judging are separate commands: collection stops cleanly when the
day's allowance is gone, every answer is cached as it is produced, and the next
day's run continues where the last one stopped. Judging runs on the other
provider and is not bound by that ceiling, so it can be done in one pass at the
end.

---

## 13. Where everything lives

| What | Where |
|---|---|
| This explanation | `docs/EVALUATION_APPROACH.md` |
| The full protocol, with the bias register and sample sizes | `evaluation/MODE_STUDY.md` |
| The staged delivery plan and its costs | `evaluation/PLAN.md` |
| How to run the suite | `evaluation/README.md` |
| Results, with every metric rated for defensibility | `evaluation/results/REPORT.md` and `CV_METRICS.md` |
| The study itself, including the decision rule in its opening comment | `evaluation/scripts/task7_modes.py` |
| The judge, its rubrics and its schemas | `evaluation/harness/judge.py`, `quality_metrics.py`, `pedagogy.py` |
| The tutor's behaviour rules and how each is measured | `docs/INSTRUCTOR_MANUAL.md` |
