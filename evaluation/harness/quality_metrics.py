"""Answer-quality metrics, graded by the Claude judge.

Two calls per answer, each returning a schema-validated verdict:

  grade_answer -> faithfulness (supported claims over total), the unsupported
                  claims themselves, answer relevance, and correctness against
                  the benchmark's reference answer.
  context_pr   -> context precision (were the retrieved chunks relevant?) and
                  context recall (did they cover the reference answer?).

Splitting them this way is deliberate. Context precision and recall grade
retrieval; faithfulness and correctness grade generation. Keeping them in
separate calls with separate rubrics stops a judge that is unimpressed by the
answer from marking the retrieval down with it, which is the failure the RAG
Triad exists to prevent.

Every schema puts its reasoning field before its score field. Constrained
decoding follows schema order, so the judge writes the justification first and
then commits to a number, rather than picking a number and rationalising it.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

from . import judge

Correctness = Literal["correct", "partially_correct", "incorrect"]


class AnswerGrade(BaseModel):
    """Faithfulness, relevance and correctness for one answer."""

    faithfulness_reasoning: str = Field(
        description=(
            "Which factual claims the answer makes, and which of them the sources "
            "support. Quote any claim the sources do not support."
        )
    )
    claims_total: int = Field(
        description="Number of discrete factual claims in the answer, excluding "
        "questions posed to the student, study advice, hedges and citation markers."
    )
    claims_supported: int = Field(
        description="How many of those claims the sources state or clearly entail."
    )
    hallucinated_claims: list[str] = Field(
        description="The claims not supported by the sources, quoted. Empty when all are supported."
    )

    relevance_reasoning: str = Field(
        description="Whether the answer addresses the question that was actually asked."
    )
    relevance: float = Field(
        description="0.0 to 1.0 rating of how directly the answer addresses the question."
    )

    correctness_reasoning: str = Field(
        description="How the answer compares with the reference answer, naming any disagreement."
    )
    correctness: Correctness = Field(
        description="correct, partially_correct, or incorrect against the reference answer."
    )


class ContextGrade(BaseModel):
    """Retrieval precision and recall for one question."""

    precision_reasoning: str = Field(
        description="Which numbered chunks were useful for this question and which were noise."
    )
    chunk_relevant: list[bool] = Field(
        description="One entry per retrieved chunk, in order: true when the chunk "
        "helps answer the question."
    )

    recall_reasoning: str = Field(
        description="Which key facts of the reference answer appear in the chunks, and which are missing."
    )
    reference_facts_total: int = Field(
        description="Number of key facts in the reference answer."
    )
    reference_facts_covered: int = Field(
        description="How many of those facts at least one chunk supports."
    )


_GRADE_SYS = """You grade a study tutor's answer against the material it was given.

You receive the student's QUESTION, the SOURCES the tutor was allowed to use, the \
tutor's ANSWER, and a REFERENCE answer written by a human.

Grade three things independently, even when that produces a mixed verdict.

## Faithfulness

Break the ANSWER into discrete factual claims about the subject matter. Ignore \
questions posed to the student, study advice, hedges, encouragement and citation \
markers: they are not claims. A claim counts as supported only if the SOURCES state \
it or it follows clearly from what they state. Paraphrase and reorganisation are \
supported; correct outside knowledge is not.

An answer that declines to answer, or says the material does not cover the question, \
makes no claims: report zero claims rather than marking it unfaithful.

## Relevance

How directly does the ANSWER address the QUESTION, ignoring whether it is grounded \
and ignoring whether it is correct? Note that this tutor has three modes, and two of \
them answer with guiding questions or partial hints on purpose. A hint or a question \
that moves the student towards the answer to the question they asked is relevant; \
judge whether the reply engages with what was asked, not whether it hands over the \
solution.

## Correctness

Compare the ANSWER with the REFERENCE. "correct" means it conveys what the reference \
conveys; "partially_correct" means some of it, or it is right but incomplete; \
"incorrect" means it contradicts the reference or misses its substance entirely. \
Where no reference is supplied, judge against the SOURCES and say so in your reasoning.

Write the reasoning for each metric before its scores. Two or three sentences each, \
quoting the specific phrase you are reacting to."""


_CTX_SYS = """You assess retrieval quality for a question-answering system over a \
university course's own material.

You receive the QUESTION, a REFERENCE answer, and a numbered list of retrieved \
CONTEXT chunks. You are grading the retrieval, not any answer.

## Precision

For each chunk in order, decide whether it is useful for answering the QUESTION. A \
chunk on the right topic that does not contain anything the question needs is not \
useful. Return one boolean per chunk, in the order the chunks were given, with no \
entries missing or added.

## Recall

Break the REFERENCE answer into its key facts, then decide for each whether at least \
one chunk supports it. Report both the total and the covered count.

Write the reasoning for each metric before its numbers, citing chunk numbers."""


def grade_answer(
    question: str,
    answer: str,
    context: str,
    reference: str,
) -> tuple[AnswerGrade, judge.JudgeResult]:
    """Grade one answer. Returns (verdict, call record)."""
    user = (
        f"<question>\n{question.strip()}\n</question>\n\n"
        f"<sources>\n{context.strip() or '(no sources were retrieved)'}\n</sources>\n\n"
        f"<answer>\n{answer.strip()}\n</answer>\n\n"
        f"<reference>\n{(reference or '(none provided)').strip()}\n</reference>\n\n"
        "Grade this answer on faithfulness, relevance and correctness."
    )
    return judge.parse(_GRADE_SYS, user, AnswerGrade)


def context_pr(
    question: str,
    contexts: list[str],
    reference: str,
) -> tuple[ContextGrade, judge.JudgeResult]:
    """Grade the retrieved context. Returns (verdict, call record)."""
    numbered = "\n\n".join(f"[Chunk {i}]\n{c.strip()}" for i, c in enumerate(contexts, start=1))
    user = (
        f"<question>\n{question.strip()}\n</question>\n\n"
        f"<reference>\n{(reference or '(none provided)').strip()}\n</reference>\n\n"
        f"<context>\n{numbered or '(no chunks were retrieved)'}\n</context>\n\n"
        f"Grade these {len(contexts)} chunks on precision and recall."
    )
    return judge.parse(_CTX_SYS, user, ContextGrade)


# --- Deriving the reported numbers -------------------------------------------
# The judge returns counts; the ratios are computed here so every table in the
# report divides them the same way, and so a malformed count (more supported
# claims than claims) cannot produce a faithfulness above 1.


def faithfulness(grade: AnswerGrade) -> float | None:
    """Supported claims over total claims. None when the answer had no claims,
    which is the refusal case: there is nothing to be faithful about."""
    total = max(grade.claims_total, 0)
    if total == 0:
        return None
    return round(min(grade.claims_supported, total) / total, 4)


def precision(grade: ContextGrade) -> float | None:
    """Share of retrieved chunks the judge found useful."""
    if not grade.chunk_relevant:
        return None
    return round(sum(1 for r in grade.chunk_relevant if r) / len(grade.chunk_relevant), 4)


def recall(grade: ContextGrade) -> float | None:
    """Share of the reference answer's key facts present in the chunks."""
    total = max(grade.reference_facts_total, 0)
    if total == 0:
        return None
    return round(min(grade.reference_facts_covered, total) / total, 4)
