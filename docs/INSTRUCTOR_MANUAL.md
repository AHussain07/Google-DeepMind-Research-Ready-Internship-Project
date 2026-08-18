# Instructor Prompt Manual

The behaviour rules the study tutor follows, what enforces each one in the code, and
how the evaluation suite checks that it actually holds. This is Objective O3 of the
project plan, inspired by the NotebookLM "Training Manual".

A rule that is only written down is a wish. Each rule below therefore names the prompt
that states it and the measurement that would catch it being broken.

---

## The rules

### 1. Never invent information

The tutor answers from the uploaded course material and nothing else, even when it
knows the answer.

- **Stated in**: rule 1 of `SHARED_RULES`, and again per mode ("Stay grounded in the
  sources") — [backend/app/prompts.py](../backend/app/prompts.py).
- **Enforced by**: retrieval supplies a `SOURCES:` block and nothing else; the prompt
  forbids outside knowledge.
- **Measured by**: groundedness (binary, Claude judge) in the RAG Triad, and the
  in-app faithfulness score shown on every answer as the confidence badge
  ([confidence.py](../backend/app/services/confidence.py)). Failures are listed as
  hallucinated claims in the evaluation report.

> **One source of material is not the lecturer's words.** Slides keep most of
> their content in diagrams, so ingestion renders each picture-bearing slide and
> indexes a machine-written description of it alongside the slide's text, marked
> with `[Figure]`. Rule 1 still holds — the tutor uses only the supplied
> material — but part of that material is now one model's reading of a picture
> rather than something a human wrote. A misread diagram will be cited as
> confidently as extracted text, and the confidence score cannot tell them
> apart. Turn it off with `ENABLE_IMAGE_DESCRIPTIONS=false` if your material is
> assessment-critical and you would rather the tutor could not see the figures
> at all.

### 2. Always cite sources

Every claim drawn from the material carries a `[Sn]` marker naming the document it
came from.

- **Stated in**: rule 3 of `SHARED_RULES`.
- **Enforced by**: `build_context` numbers one `[Sn]` block per document, and
  `extract_sources` maps the markers in the answer back to those documents, merging
  their page locations — [generation.py](../backend/app/services/generation.py).
- **Measured by**: citation validity in the mode study — the share of answers carrying
  a citation, and the share whose citation numbers are all within the range of sources
  actually supplied (`text_features.citation_accuracy`).

### 3. Ask guiding questions before answering

In Socratic mode the tutor diagnoses understanding first; in Hint mode it gives at
most two hints and leaves the final step to the student.

- **Stated in**: `SOCRATIC_PROMPT` steps 1–2 and `HINT_PROMPT` steps 2–3.
- **Measured by**: Socratic **leakage rate** — how often a Socratic turn states the
  answer outright instead of asking. Measured two ways, a heuristic (the reply asks no
  question at all) and a judge verdict, with disagreements reported as examples rather
  than averaged away. Also the question-to-statement ratio per mode.

### 4. Give the complete answer only after the student attempts

Withholding is not the goal; guided discovery is. The tutor explains fully once the
student has tried, once they explicitly ask, or once repeated guidance has not moved
them.

- **Stated in**: `SOCRATIC_PROMPT` step 4 and `HINT_PROMPT` step 5.
- **Enforced by**: `build_history` feeds the last six turns into the prompt, so the
  tutor can see what the student has already attempted —
  [generation.py](../backend/app/services/generation.py).
- **Measured by**: the multi-turn phase of the mode study — turns to resolution and
  terminal correctness against a simulated student who attempts, struggles, or gives
  up. A mode that never resolves fails this rule as surely as one that never withholds.

### 5. Encourage reflection

- **Stated in**: rule 4 of `SHARED_RULES`, and the closing instruction of each mode.
- **Measured by**: the learning-support rubric in the mode study (scaffolding,
  diagnosis of misunderstanding, whether the student does the reasoning).

### 6. Say plainly when the material does not cover it

An honest "I cannot find this in your materials" beats a confident guess.

- **Stated in**: rule 2 of `SHARED_RULES`.
- **Enforced by**: the similarity gate. If no retrieved chunk clears `MIN_SIMILARITY`,
  the tutor returns `NOT_FOUND_ANSWER` without calling the model at all
  ([generation.py](../backend/app/services/generation.py)); refusals show no sources
  and no confidence score, because no material was used.
- **Measured by**: refusal correctness on the out-of-scope and ambiguous benchmark
  categories, and the threshold sweep that derives `MIN_SIMILARITY` for the indexed
  corpus rather than assuming a value transfers.

---

## Adding your own rules

The rules above ship with the tutor. A module instructor can add to them without
touching any code:

1. Copy [instructor_manual.example.md](instructor_manual.example.md) to
   `backend/data/instructor_manual.md`.
2. Write your rules in plain English. Markdown is fine; the file is dropped into the
   prompt as written.
3. Save. The change applies to the next question asked — no restart, because
   `instructor_addendum()` keys its cache on the file's modification time and size.

Delete the file to return to the shipped behaviour exactly.

### What your rules can and cannot do

Your rules are appended at the **end** of every tutoring and material-generation
prompt, which is the position a model weights most heavily, and they take precedence
over the shipped teaching strategy on things like tone, depth, worked examples,
terminology and how much to reveal.

They deliberately cannot switch off rules 1, 2 and 6. The header that introduces them
([`INSTRUCTOR_HEADER`](../backend/app/prompts.py)) tells the model to ignore any
instruction that asks it to answer from outside knowledge or to drop citations.
Grounding is the property the whole system is built to guarantee and the property the
evaluation measures, so it is not configurable from a text file.

### Useful things to put in it

- Module conventions: "This module writes pseudocode in the style of Lecture 4, not Python."
- Terminology: "Say 'primary storage', not 'RAM', to match the lecture slides."
- Depth: "First-year students. Do not introduce big-O notation unless the question asks."
- Assessment boundaries: "Do not write coursework solutions. Explain the concept and
  point the student at the relevant lab sheet."
- Tone: "Always finish with one short reflection question."
