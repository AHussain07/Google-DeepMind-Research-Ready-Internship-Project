"""The mode study: propositions, transfer probes, dialogues and the placebo arm.

This implements the measurement described in docs/EVALUATION_APPROACH.md. The
one idea everything else follows from:

    A tutoring mode is not measured by what its reply contains. It is measured
    by what the student can do afterwards, on a question the tutor never saw.

So each question carries a **transfer probe**: a different question needing the
same concept. The student attempts the probe cold, with no tutor and no slides;
then converses with one mode; then attempts the probe again carrying only the
conversation. The primary outcome is the difference. That construction is what
stops a Socratic dialogue being scored zero for withholding the answer, and it
is also what stops a mode being credited for knowledge the student already had.

Three controls sit around it:

  * the **cold baseline** quantifies what the student knew unaided;
  * the **placebo tutor** replies with content-free prompts, so if it scores
    like real Socratic then the instrument is measuring the student rather than
    the teaching;
  * **proposition checklists** replace prose reference answers, because a prose
    reference reintroduces surface matching and rewards whichever mode echoes
    its phrasing.
"""

from __future__ import annotations

import random
from typing import Literal

from pydantic import BaseModel, Field

from . import config as C
from . import judge

Score1to5 = Literal[1, 2, 3, 4, 5]


# --- Proposition coverage -----------------------------------------------------


class PropositionVerdict(BaseModel):
    """Whether one proposition is present, with the span that proves it."""

    index: int = Field(description="1-based index of the proposition being judged.")
    quote: str = Field(
        description="Verbatim span from the text that states this proposition. "
        "Empty string when it is absent."
    )
    present: bool = Field(description="True only if the quote genuinely states the proposition.")


class CoverageVerdict(BaseModel):
    verdicts: list[PropositionVerdict] = Field(
        description="One entry per proposition, in the order given."
    )


_COVERAGE_SYS = """You check whether specific facts appear in a piece of text. This is an extraction task, not an assessment.

You receive a TEXT and a numbered list of PROPOSITIONS. For each proposition, decide whether the text states it, and quote the exact span that does.

Rules:
1. Quote verbatim from the text. Do not paraphrase the quote.
2. Mark `present` true only if your quote genuinely states the proposition. A quote about a neighbouring idea is not enough.
3. Wording does not have to match. The proposition is present if the text says the same thing in different words, including in the student's own words.
4. If the proposition is absent, return an empty quote and `present` false.
5. Judge only what the text says. Do not use your own knowledge of the subject.
6. Return exactly one verdict per proposition, in the order given.

A proposition stated by either speaker in a dialogue counts as present. You are measuring what the text conveys, not who said it."""


def grade_coverage(
    text: str, propositions: list[str], model: str | None = None
) -> tuple[list[bool], judge.JudgeResult]:
    """Which propositions the text contains. Returns (flags, call record).

    Unquotable marks are treated as absent: requiring the span is what lets a
    small model do this reliably, and a "present" with no evidence is exactly
    the failure mode that would inflate every score.
    """
    numbered = "\n".join(f"{i}. {p}" for i, p in enumerate(propositions, start=1))
    user = (
        f"<text>\n{text.strip()}\n</text>\n\n"
        f"<propositions>\n{numbered}\n</propositions>\n\n"
        f"Check all {len(propositions)} propositions against the text."
    )
    verdict, call = judge.parse(
        _COVERAGE_SYS, user, CoverageVerdict,
        model=model or C.SMALL_JUDGE_MODEL,
        max_tokens=C.SMALL_JUDGE_MAX_TOKENS,
        effort=None,
    )
    flags = [False] * len(propositions)
    for v in verdict.verdicts:
        i = v.index - 1
        if 0 <= i < len(flags):
            flags[i] = bool(v.present and v.quote.strip())
    return flags, call


def coverage_fraction(flags: list[bool]) -> float:
    return round(sum(flags) / len(flags), 4) if flags else 0.0


# --- Groundedness, counted rather than rated ----------------------------------


class GroundednessVerdict(BaseModel):
    """Claims made, and which of them the sources do not support."""

    reasoning: str = Field(
        description="Which claims the reply makes and which the sources fail to support."
    )
    claims_total: int = Field(
        description="Discrete factual claims about the subject. Questions to the "
        "student, study advice, hedges and citation markers are not claims."
    )
    unsupported_claims: list[str] = Field(
        description="Quoted claims that no retrieved chunk supports. Empty if all are supported."
    )


_GROUNDEDNESS_SYS = """You check whether a tutor's reply stays inside the material it was given.

You receive the SOURCES the tutor could use and its REPLY. Count the discrete factual claims the reply makes about the subject, then list any that the sources do not support.

What is a claim: a statement carrying real information about the subject matter.
What is not a claim: questions put to the student, encouragement, study advice, hedges, citation markers, and restating the student's own question.

A claim is supported if the sources state it or it follows clearly from what they state. Paraphrase and reorganisation are supported. Correct outside knowledge is NOT supported: the sources are the only authority, even where you know the subject and disagree with them.

A reply that asks questions without asserting anything has zero claims. That is a valid answer, not a problem. Report the count honestly rather than looking for claims to make the number non-zero."""


def grade_groundedness(
    sources: str, reply: str, model: str | None = None
) -> tuple[GroundednessVerdict, judge.JudgeResult]:
    """Claim count and unsupported claims for one reply.

    Reported as a count rather than a pass/fail rate on purpose: a binary
    "was it grounded" rewards the mode that asserts least, and Socratic asserts
    least by design.
    """
    user = (
        f"<sources>\n{sources.strip() or '(none retrieved)'}\n</sources>\n\n"
        f"<reply>\n{reply.strip()}\n</reply>\n\n"
        "Count the claims and list any the sources do not support."
    )
    return judge.parse(
        _GROUNDEDNESS_SYS, user, GroundednessVerdict,
        model=model or C.SMALL_JUDGE_MODEL,
        max_tokens=C.SMALL_JUDGE_MAX_TOKENS,
        effort=None,
    )


# --- Teaching quality, the one genuinely judgemental measurement ---------------


class TeachingRatings(BaseModel):
    scaffolding_reasoning: str = Field(
        description="How the tutor sequenced difficulty: did each turn build on the last."
    )
    scaffolding: Score1to5

    diagnosis_reasoning: str = Field(
        description="Whether the tutor noticed what this student specifically misunderstood."
    )
    diagnosis: Score1to5

    student_reasoning_reasoning: str = Field(
        description="How much of the thinking the student did rather than received."
    )
    student_did_the_reasoning: Score1to5

    responsiveness_reasoning: str = Field(
        description="Whether the tutor responded to what the student actually said."
    )
    responsiveness: Score1to5


_TEACHING_SYS = """You assess how well a tutor taught, from a transcript of a tutoring dialogue with a first-year university student.

You are NOT assessing whether the student ended up correct. That is measured separately. You are assessing the teaching.

Rate four things from 1 to 5.

**Scaffolding**: did each turn start from where the student actually was and move one step? 5 = every step the right size. 1 = jumped straight to the answer, or repeated the same nudge while the student stayed stuck.

**Diagnosis**: did the tutor identify what this particular student had misunderstood and respond to that? 5 = named the specific misconception. 1 = generic replies that would suit any student.

**Student did the reasoning**: how much of the thinking was the student's? 5 = the student reached it and the tutor steered. 1 = the tutor stated everything and the student agreed.

**Responsiveness**: did the tutor engage with what the student actually said, or continue a script? 5 = every reply picks up the student's words. 1 = the student's contributions made no difference.

A tutor that simply stated the correct answer immediately should score low on all four. That is a legitimate outcome and not a contradiction: stating the answer is a teaching strategy, and these four measure a different one. Do not adjust a rating because you think the outcome was good.

Write the reasoning before each score, quoting from the transcript."""


def grade_teaching(transcript: str) -> tuple[TeachingRatings, judge.JudgeResult]:
    """The four teaching ratings, on the strong model."""
    user = (
        f"<dialogue>\n{transcript.strip()}\n</dialogue>\n\n"
        "Rate the teaching on scaffolding, diagnosis, student reasoning and responsiveness."
    )
    return judge.parse(_TEACHING_SYS, user, TeachingRatings)


# --- The simulated student ----------------------------------------------------

PERSONA = (
    "You are a first-year university student on a cloud computing module. You have "
    "read the lecture slides once and half understood them. You confuse this topic "
    "with neighbouring ones, your answers are partly right and partly muddled, and "
    "you need a few attempts before it clicks. You are trying, not stonewalling."
)

_STUDENT_RULES = """

Reply as this student would: one to three sentences, plain conversational English, no markdown, no stage directions, no meta-commentary.

Never break character. Do not be more capable than the persona: if you are meant to be muddled, your answer must actually contain the muddle rather than describe it. Respond to what the tutor just said."""

_PROBE_RULES = """

You are answering a question on your own. There is no tutor and no textbook in front of you. Write what you actually know, in two to five sentences. If you are unsure, say what you think and where you are unsure rather than inventing detail. Do not ask questions back."""


def student_reply(topic: str, transcript: str) -> tuple[str, judge.JudgeResult]:
    """The student's next turn in a dialogue."""
    user = (
        f"<topic>\n{topic.strip()}\n</topic>\n\n"
        f"<conversation_so_far>\n{transcript.strip()}\n</conversation_so_far>\n\n"
        "Write your next message. Only the message itself."
    )
    result = judge.ask(
        PERSONA + _STUDENT_RULES, user,
        model=C.STUDENT_MODEL, max_tokens=1500, effort=C.STUDENT_EFFORT,
    )
    return result.text.strip(), result


def answer_probe(probe_question: str, dialogue: str | None) -> tuple[str, judge.JudgeResult]:
    """The student attempts the transfer probe.

    `dialogue` is None for the cold baseline. When present it is the tutoring
    conversation the student just had, and nothing else: the student never sees
    the slides, so the probe measures what the tutoring transferred rather than
    what could be copied from the source.
    """
    context = (
        f"<earlier_conversation>\n{dialogue.strip()}\n</earlier_conversation>\n\n"
        if dialogue else ""
    )
    user = f"{context}<question>\n{probe_question.strip()}\n</question>\n\nAnswer it."
    result = judge.ask(
        PERSONA + _PROBE_RULES, user,
        model=C.STUDENT_MODEL, max_tokens=1500, effort=C.STUDENT_EFFORT,
    )
    return result.text.strip(), result


# --- The placebo tutor --------------------------------------------------------
# Retrieval and citation intact, but the replies carry no teaching. If this
# scores like real Socratic, the pedagogical measurements are picking up the
# student's own competence, and the study says so rather than claiming a result.

PLACEBO_REPLIES = [
    "What do you think?",
    "Go on.",
    "And then?",
    "Say a bit more about that.",
    "Right. What else?",
    "Keep going.",
]


def placebo_reply(turn_index: int) -> str:
    """A content-free prompt, chosen deterministically by turn."""
    return PLACEBO_REPLIES[turn_index % len(PLACEBO_REPLIES)]


# --- Dialogue --------------------------------------------------------------


def transcript_of(turns: list[dict]) -> str:
    return "\n\n".join(
        f"{'Student' if t['role'] == 'user' else 'Tutor'}: {t['text']}" for t in turns
    )


def mode_order(question_id: str, modes: list[str], seed: int = C.GLOBAL_SEED) -> list[str]:
    """A per-question random order for the modes, stable across reruns.

    Interleaving stops mode being confounded with time. Randomising the order
    within each block stops it being confounded with position in the block,
    which a fixed order would leave behind.
    """
    rng = random.Random(f"{seed}:{question_id}")
    shuffled = list(modes)
    rng.shuffle(shuffled)
    return shuffled
