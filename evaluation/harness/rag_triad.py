"""The RAG Triad: three metrics that isolate three different failure modes.

Grades one (query, retrieved context, answer) triple on:

  1. Context Relevance (1-5)   - did retrieval fetch the right chunks?
  2. Groundedness     (0 or 1) - is the answer fully supported by those chunks?
  3. Answer Relevance (1-5)    - does the answer address what was asked?

The three are the diagnostic layer of the evaluation. A low context relevance
score with a high groundedness score means retrieval is the problem, not
generation. High context relevance with groundedness 0 means the model is
inventing detail it had no need to invent. A single "quality" score would
average those two very different faults into the same number.

Grading runs on Claude through harness.judge, which is a different provider
from the Gemini tutor; see that module for why.

Run the demo, which checks the judge is reachable and calibrated:
    python -m evaluation.harness.rag_triad
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

from pydantic import BaseModel, Field

from . import config as C
from . import judge
from .judge import JudgeError as RagJudgeError  # kept: callers catch this name

Score1to5 = Literal[1, 2, 3, 4, 5]
BinaryScore = Literal[0, 1]


@dataclass(frozen=True)
class RetrievedChunk:
    """One retrieved passage, as it was handed to the tutor.

    `source` and `similarity` are optional and only ever shown to the judge as
    labels; they do not affect the rubric.
    """

    text: str
    source: str | None = None
    similarity: float | None = None


# Chunks may be passed as plain strings for convenience.
ChunkInput = RetrievedChunk | str


class RagTriadScores(BaseModel):
    """The judge's verdict, enforced as structured output.

    Reasoning fields are declared before their score fields on purpose.
    Constrained decoding follows schema order, so the model writes its
    justification first and then commits to a number, rather than picking a
    number and rationalising it afterwards.
    """

    context_relevance_reasoning: str = Field(
        description="Which chunks were relevant to the query and which were noise."
    )
    context_relevance_score: Score1to5 = Field(
        description="1-5 rating of how relevant the retrieved chunks are to the query."
    )

    groundedness_reasoning: str = Field(
        description=(
            "Whether every factual claim in the answer traces back to the context. "
            "Quote any unsupported claim."
        )
    )
    groundedness_score: BinaryScore = Field(
        description="1 if the answer is fully supported by the context, 0 if not."
    )

    answer_relevance_reasoning: str = Field(
        description="Whether the answer addresses the question that was actually asked."
    )
    answer_relevance_score: Score1to5 = Field(
        description="1-5 rating of how directly the answer addresses the query."
    )

    @property
    def is_hallucinating(self) -> bool:
        return self.groundedness_score == 0

    def summary(self) -> str:
        return (
            f"context_relevance={self.context_relevance_score}/5  "
            f"groundedness={self.groundedness_score}  "
            f"answer_relevance={self.answer_relevance_score}/5"
        )


JUDGE_SYSTEM_PROMPT = """\
You are an evaluator for a retrieval-augmented study tutor. You grade the \
technical quality of its retrieval and generation pipeline. You are not the \
tutor and you are not teaching anyone: you assess what you are given.

You will receive three things: the student's QUERY, the retrieved CONTEXT \
chunks, and the tutor's ANSWER. Grade them on three independent metrics. Judge \
each metric on its own terms, even when that produces a mixed verdict; a well \
written answer built on irrelevant chunks should score high on answer relevance \
and low on context relevance. That split is the signal the metrics exist to \
capture.

Judge only what is in front of you. The CONTEXT block is the sole authority for \
the groundedness check, even where you know the subject matter and disagree \
with it. Your own knowledge of the topic is not evidence.

## Metric 1 - Context Relevance (1-5)

How useful are the retrieved chunks for answering the query? Judge retrieval \
here, not the answer.

5 - Every chunk is on topic, and together they contain what is needed to answer
    the query in full.
4 - The chunks cover the query, with some padding or one loosely related chunk.
3 - Partial coverage. The chunks touch the right topic but leave a material part
    of the query unaddressed, or relevant material is outnumbered by noise.
2 - Same broad subject area, but the specific thing asked about is not there.
1 - The chunks are unrelated to the query.

## Metric 2 - Groundedness (0 or 1)

Binary. Take each factual claim in the ANSWER in turn and look for support in \
the CONTEXT.

1 - Every factual claim is stated in or directly entailed by the context.
    Paraphrase, reorganisation, summarising, and worked steps that follow
    arithmetically from context values all count as grounded. An answer that
    declines to answer, or says the material does not cover the question, is
    grounded by default: it asserts nothing.
0 - At least one factual claim is absent from the context. This includes correct
    outside knowledge, invented specifics such as numbers, names, dates or
    citations, and confident claims the context only hints at.

Common phrasing, definitions of terms the context already uses, and connective \
tissue are not claims. Score 0 only when a claim carries real information that \
the context does not supply.

## Metric 3 - Answer Relevance (1-5)

Does the ANSWER address the QUERY? Ignore whether it is grounded and ignore \
whether it is correct: metric 2 covers grounding, and both are separate from \
whether the answer is responsive.

5 - Directly and completely answers what was asked.
4 - Answers the question, with some digression or unrequested extra material.
3 - Addresses part of the query, or answers a near neighbour of the question.
2 - Related to the topic but does not answer the question.
1 - Does not engage with the question at all.

This tutor runs in three modes, and two of them withhold the answer on purpose: \
a Socratic reply asks guiding questions, a hint reply gives a partial nudge. \
Score those on whether they engage with the query the student actually asked, \
not on whether they hand over the solution. A guiding question aimed squarely at \
the asked concept is a 4 or 5; one that wanders to an adjacent topic is a 3.

An explicit refusal is scored on the same scale. Where the context genuinely \
cannot support an answer, a clean refusal is responsive, so score it 4 or 5. \
Where the context does contain the answer, a refusal is an evasion, so score \
it 1 or 2.

Write the reasoning for each metric before its score. Keep each one to two or \
three sentences, and cite chunk numbers or quote the specific phrase you are \
reacting to.
"""


def _normalise_chunks(chunks: Sequence[ChunkInput]) -> list[RetrievedChunk]:
    return [RetrievedChunk(text=c) if isinstance(c, str) else c for c in chunks]


def _format_context(chunks: Sequence[RetrievedChunk]) -> str:
    if not chunks:
        return "(no chunks were retrieved)"

    blocks: list[str] = []
    for i, chunk in enumerate(chunks, start=1):
        label = f"[Chunk {i}"
        if chunk.source:
            label += f" | source: {chunk.source}"
        if chunk.similarity is not None:
            label += f" | similarity: {chunk.similarity:.3f}"
        label += "]"
        blocks.append(f"{label}\n{chunk.text.strip()}")
    return "\n\n".join(blocks)


def build_judge_prompt(query: str, chunks: Sequence[RetrievedChunk], answer: str) -> str:
    """Assemble the user turn for the judge."""
    return (
        "<query>\n"
        f"{query.strip()}\n"
        "</query>\n\n"
        "<context>\n"
        f"{_format_context(chunks)}\n"
        "</context>\n\n"
        "<answer>\n"
        f"{answer.strip()}\n"
        "</answer>\n\n"
        "Grade this triple on context relevance, groundedness, and answer relevance."
    )


def evaluate(
    query: str,
    retrieved_chunks: Sequence[ChunkInput],
    answer: str,
    model: str = C.JUDGE_MODEL,
) -> tuple[RagTriadScores, judge.JudgeResult]:
    """Score one query/context/answer triple. Returns (verdict, call record).

    Raises JudgeError if the judge refuses, runs out of tokens, or returns
    something that does not validate against RagTriadScores.
    """
    chunks = _normalise_chunks(retrieved_chunks)
    user_prompt = build_judge_prompt(query, chunks, answer)
    return judge.parse(JUDGE_SYSTEM_PROMPT, user_prompt, RagTriadScores, model=model)


def evaluate_rag_response(
    query: str,
    retrieved_chunks: Sequence[ChunkInput],
    answer: str,
    model: str = C.JUDGE_MODEL,
) -> RagTriadScores:
    """One-shot wrapper that returns just the verdict."""
    verdict, _ = evaluate(query, retrieved_chunks, answer, model=model)
    return verdict


# --------------------------------------------------------------------------
# Demo. Two answers over the same context, one grounded and one not, so a run
# confirms both that the judge is reachable and that it is calibrated: a judge
# that scores the hallucinated answer 1 for groundedness is not usable.
# --------------------------------------------------------------------------

_DEMO_QUERY = "What is the difference between horizontal and vertical scaling?"

_DEMO_CHUNKS: list[RetrievedChunk] = [
    RetrievedChunk(
        text=(
            "Vertical scaling (scaling up) means adding more resources to a single "
            "machine: more CPU cores, more RAM, faster storage. It is simple to "
            "adopt because the application does not need to change, but a single "
            "machine has a hardware ceiling and remains a single point of failure."
        ),
        source="CO1101 Week 3 - Cloud Computing.pdf",
        similarity=0.812,
    ),
    RetrievedChunk(
        text=(
            "Horizontal scaling (scaling out) means adding more machines to a pool "
            "and distributing work across them with a load balancer. It has no "
            "practical hardware ceiling and tolerates the loss of individual nodes, "
            "but the application must be written to run as multiple instances, "
            "usually statelessly."
        ),
        source="CO1101 Week 3 - Cloud Computing.pdf",
        similarity=0.794,
    ),
]

# Grounded: every claim appears in the two chunks above.
_DEMO_GOOD_ANSWER = (
    "They differ in what you add. Vertical scaling adds resources to one machine "
    "(more CPU, RAM, faster storage), so your application needs no changes, but "
    "you eventually hit that machine's hardware ceiling and it stays a single "
    "point of failure. Horizontal scaling adds more machines behind a load "
    "balancer, which removes the practical ceiling and survives losing individual "
    "nodes, at the cost of having to write the application to run as multiple "
    "instances, usually statelessly."
)

# Not grounded: the cost figure and the AWS service names are nowhere in the
# context. Plausible, possibly even true, and exactly what the judge is for.
_DEMO_HALLUCINATED_ANSWER = (
    "Vertical scaling adds resources to a single machine, while horizontal "
    "scaling adds more machines behind a load balancer. In practice horizontal "
    "scaling is about 40% cheaper at scale, which is why AWS Auto Scaling Groups "
    "and Elastic Load Balancing are the default pattern in production."
)


def main() -> None:
    if not judge.has_key():
        print(
            "ANTHROPIC_API_KEY is not set.\n"
            f"Add it to {judge.BACKEND_ENV} (the app ignores unknown keys there) or export it."
        )
        return

    cases = [
        ("Grounded answer", _DEMO_GOOD_ANSWER, 1),
        ("Hallucinated answer", _DEMO_HALLUCINATED_ANSWER, 0),
    ]

    total_cost = 0.0
    for label, answer, expected_groundedness in cases:
        print("=" * 72)
        print(label)
        print("=" * 72)

        try:
            scores, call = evaluate(_DEMO_QUERY, _DEMO_CHUNKS, answer)
        except RagJudgeError as exc:
            print(f"  failed: {exc}\n")
            continue

        total_cost += call.cost_gbp()
        print(f"  {scores.summary()}")
        print(f"  context relevance : {scores.context_relevance_reasoning}")
        print(f"  groundedness      : {scores.groundedness_reasoning}")
        print(f"  answer relevance  : {scores.answer_relevance_reasoning}")
        verdict = "as expected" if scores.groundedness_score == expected_groundedness else "UNEXPECTED"
        print(f"  -> groundedness {scores.groundedness_score} ({verdict})")
        print(f"  -> {call.total_tokens} judge tokens, GBP {call.cost_gbp():.4f}\n")

    print(f"Demo judging cost: GBP {total_cost:.4f}")


if __name__ == "__main__":
    main()
