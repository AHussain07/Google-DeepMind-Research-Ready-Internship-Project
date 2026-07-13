# Evaluation

Measures the three ways the tutor can fail a student: it retrieves the wrong
slide, it answers a question it has no material for, or it says something the
material does not support.

## Running it

From `backend/`, with the venv active:

```bash
# Retrieval quality + the refusal threshold sweep. Needs the embedding model
# only, so it costs no Gemini quota.
python -m eval.run --corpus data/uploads/<your-deck>.pptx

# Also generate an answer per question and score its faithfulness. This calls
# Gemini twice per question, so it does cost quota.
python -m eval.run --corpus data/uploads/<your-deck>.pptx --with-generation
```

The corpus is indexed into a throwaway FAISS index, so a run never touches the
real uploads or records. Results are written to `eval/results/`.

## The gold set

`questions.json` holds 26 answerable questions, each tagged with the slides that
genuinely contain the answer, and 10 out-of-scope questions the tutor should
refuse. Several out-of-scope questions are deliberately *near* the domain
("What is the time complexity of quicksort?") rather than absurd, because a
threshold that only rejects questions about baking is not doing any real work.

Retrieval is judged on **locations, not chunk ids**: a question is answerable
from a slide however that slide happened to be chunked, so scoring on chunk ids
would penalise a chunking change that is actually harmless.

The gold set is written against one deck. Re-write it, and re-run the sweep, for
a different corpus.

## Metrics

| Metric | What it answers |
| --- | --- |
| Hit rate @k | Did the right slide come back at all, within the top k? |
| MRR | Did it come back *first*? Generation reads the chunks in order, so rank matters. |
| Refusal precision / recall | Does the similarity threshold separate answerable questions from out-of-scope ones? |
| Faithfulness | Of the claims in an answer, what share are supported by the retrieved context? |

Faithfulness reuses `confidence.faithfulness_score`, the same function behind
the live confidence badge, so the offline metric and the number shown to the
student are the same construct rather than two things that happen to share a
name.

## Result: MIN_SIMILARITY was doing nothing

The sweep is the reason `MIN_SIMILARITY` is `0.48` and not the original `0.30`.

On the week 1 Cloud Computing deck the top-1 similarity distributions separate
cleanly:

| | min | mean | max |
| --- | --- | --- | --- |
| In scope (26 questions) | 0.512 | 0.686 | 0.804 |
| Out of scope (10 questions) | 0.333 | 0.385 | **0.460** |

Every out-of-scope question scores **above 0.30**. The old default therefore
never fired: the tutor would answer "What is the Krebs cycle?" from whatever
cloud-computing chunks came back rather than refusing. The guardrail existed in
the code and was inert in practice.

Any threshold in the 0.46–0.51 gap answers all 26 in-scope questions and refuses
all 10 out-of-scope ones (precision 1.00, recall 1.00, F1 1.00). `0.48` sits
inside that band.

Retrieval on the same deck: hit rate @5 of 1.000, MRR 0.835, hit rate @1 of
0.731.

### Caveat worth stating in the write-up

This is tuned on a single 61-slide deck with 36 questions. The separating gap is
0.051, which is not wide. A different corpus — or a broader one, where in-scope
questions are less distinctive — could narrow or close it, and the threshold
should be re-derived rather than assumed to transfer.
