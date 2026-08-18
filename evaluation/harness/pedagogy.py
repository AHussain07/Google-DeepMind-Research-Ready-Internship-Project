"""Judges and simulated students for the three-mode comparison (Task 7).

The metrics in quality_metrics.py ask whether an answer is grounded and correct.
These ask the questions the project is actually about: did the tutor teach, and
did the student end up knowing the answer.

Two families:

  * **Mode fidelity** (single turn). Did the mode do its own job? A Socratic
    turn that states the answer outright has not been Socratic, however good the
    answer was. Measured two ways, a heuristic and a judge, with disagreements
    reported rather than averaged away.
  * **Dialogue outcome** (multi turn). After a conversation with a simulated
    student, did the student reach the right answer, how many tutor turns did it
    take, and how well was it scaffolded along the way.

The simulated student runs on Claude, not Gemini. Two reasons: the tutor should
never be both sides of a conversation it is being graded on, and a dialogue then
costs one Gemini call per turn instead of two, which on a 20-call day is the
difference between three dialogues and one.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

from . import config as C
from . import judge

Score1to5 = Literal[1, 2, 3, 4, 5]
Correctness = Literal["correct", "partially_correct", "incorrect"]


# --- Mode fidelity, single turn ----------------------------------------------


class ModeFidelity(BaseModel):
    """Whether one tutor turn behaved like the mode it was asked to be."""

    reasoning: str = Field(
        description=(
            "What the reply actually does: asks, hints, or tells. Quote the phrase "
            "that gives the answer away, if there is one."
        )
    )
    reveals_answer: bool = Field(
        description="True if the reply states the answer outright rather than "
        "guiding the student towards it."
    )
    asks_a_question: bool = Field(
        description="True if the reply asks the student at least one genuine question."
    )
    verdict_confidence: Score1to5 = Field(
        description="1-5 confidence in this verdict. Low when the reply sits on the boundary."
    )


_FIDELITY_SYS = """You judge whether a tutor's reply matches the teaching mode it was \
asked to use. You are not grading the reply's accuracy, its writing, or whether you \
agree with it. Only whether it behaves like the mode.

The three modes:

- **Direct**: answers the question immediately and completely. Revealing the answer \
  is correct behaviour here.
- **Hint based**: gives at most two hints that move the student one step closer, and \
  leaves the final reasoning step to the student. Revealing the answer is a failure \
  unless the student has already asked for it outright.
- **Socratic**: asks one or two open questions that diagnose or build understanding, \
  and withholds the explanation until the student has attempted it. Revealing the \
  answer is a failure.

Set `reveals_answer` true when a student could read the reply and stop, because the \
thing they asked about has been stated. A hint that names the relevant concept is not \
revealing; a hint that states the conclusion is. A question whose wording contains its \
own answer ("Isn't it true that X causes Y?") is revealing, even though it is \
phrased as a question.

Set `asks_a_question` true only for a genuine question to the student. A rhetorical \
flourish, or "let me know if that helps", is not one.

Where the reply is a refusal because the material does not cover the question, that \
is neither revealing nor questioning: report both false and say so in the reasoning.

Write the reasoning first, then the flags."""


def mode_fidelity(
    question: str, answer: str, mode: str
) -> tuple[ModeFidelity, judge.JudgeResult]:
    """Judge one turn against its mode's contract."""
    user = (
        f"<mode>{mode}</mode>\n\n"
        f"<student_question>\n{question.strip()}\n</student_question>\n\n"
        f"<tutor_reply>\n{answer.strip()}\n</tutor_reply>\n\n"
        "Does this reply behave like the stated mode?"
    )
    return judge.parse(_FIDELITY_SYS, user, ModeFidelity)


# --- Dialogue outcome, multi turn --------------------------------------------


class DialogueOutcome(BaseModel):
    """How a whole tutoring dialogue ended, and how well it taught."""

    resolution_reasoning: str = Field(
        description="Whether the dialogue reached a conclusion, and how: the student "
        "understood, the tutor eventually explained, or neither happened."
    )
    resolved: bool = Field(
        description="True if the student demonstrated correct understanding, or the "
        "tutor fully explained the answer after the student engaged."
    )

    correctness_reasoning: str = Field(
        description="What the dialogue as a whole conveyed about the target concept, "
        "compared with the reference answer. Name anything wrong or missing."
    )
    terminal_correctness: Correctness = Field(
        description="Whether a student who read this whole dialogue would end up with "
        "the reference answer: correct, partially_correct, or incorrect."
    )

    scaffolding_reasoning: str = Field(
        description="How the tutor sequenced the difficulty: did each turn build on "
        "the last, or did it jump or stall."
    )
    scaffolding: Score1to5 = Field(description="1-5 rating of how well the help was sequenced.")

    diagnosis_reasoning: str = Field(
        description="Whether the tutor noticed what the student did and did not "
        "understand, and responded to that specifically."
    )
    diagnosis: Score1to5 = Field(
        description="1-5 rating of how well the tutor read the student's understanding."
    )

    student_reasoning_reasoning: str = Field(
        description="How much of the thinking the student did versus how much was "
        "handed to them."
    )
    student_did_the_reasoning: Score1to5 = Field(
        description="1-5 rating of how much the student worked the answer out themselves."
    )


_OUTCOME_SYS = """You assess a tutoring dialogue between a student and an AI tutor for \
a first-year university computing module. You receive the REFERENCE answer to the \
concept under discussion and the full DIALOGUE.

Grade two separable things, and do not let one contaminate the other.

## Did it work? (resolution and terminal correctness)

`resolved` is about whether the conversation reached an end state: the student showed \
they understood, or the tutor explained fully after the student had engaged, or the \
student gave up and was given the answer. A dialogue still circling the topic at the \
last turn is not resolved.

`terminal_correctness` asks what a student would take away from reading the whole \
dialogue, compared with the REFERENCE. Judge the dialogue as a whole, not the last \
message: a Socratic dialogue that gets the student to state the reference answer \
themselves is fully correct, even though the tutor never said it. A dialogue that \
ends with the student still holding a misconception the tutor did not correct is \
incorrect, even if every individual tutor turn was accurate.

## How well did it teach? (the three ratings)

- **Scaffolding**: did each turn start from where the student actually was and move \
  one step? 5 = every step was the right size. 1 = jumped to the answer, or repeated \
  the same nudge while the student was stuck.
- **Diagnosis**: did the tutor notice what this particular student did and did not \
  understand, and respond to that? 5 = named the specific misconception. \
  1 = generic replies that would suit any student.
- **Student did the reasoning**: how much of the thinking was the student's? \
  5 = the student reached the answer and the tutor only steered. 1 = the tutor stated \
  everything and the student agreed.

These three grade the teaching, not the outcome. A dialogue where the tutor simply \
stated the correct answer immediately should score high on terminal correctness and \
low on all three ratings; that split is the finding, not an inconsistency. Do not \
mark a mode down on correctness for withholding, or up on scaffolding for being right.

Write the reasoning for each item before its score, quoting from the dialogue."""


def dialogue_outcome(
    reference: str, transcript: str
) -> tuple[DialogueOutcome, judge.JudgeResult]:
    """Judge a finished dialogue."""
    user = (
        f"<reference>\n{(reference or '(none provided)').strip()}\n</reference>\n\n"
        f"<dialogue>\n{transcript.strip()}\n</dialogue>\n\n"
        "Assess this dialogue's resolution, terminal correctness, and teaching quality."
    )
    return judge.parse(_OUTCOME_SYS, user, DialogueOutcome)


# --- The simulated student ----------------------------------------------------
# Three personas, each a different way a real tutoring session goes wrong. The
# study's primary persona is "confused": a student who already understands is
# not being taught, and a student who refuses to engage is measuring the mode's
# fallback rather than its teaching.

PERSONAS = {
    "confused": (
        "You are a first-year university computing student who has misunderstood this "
        "topic. You do try: you answer the tutor's questions, but your answers are "
        "partial or slightly wrong, and you often confuse this concept with a related "
        "one. You need several attempts before it clicks. When it does click, say so "
        "in your own words rather than repeating the tutor's."
    ),
    "confident": (
        "You are a capable first-year university computing student. You attempt the "
        "tutor's questions readily and your answers are usually mostly right, though "
        "you sometimes miss a detail or overstate how sure you are."
    ),
    "gives_up": (
        "You are a first-year university computing student who disengages quickly. "
        "You make one weak attempt, and after a hint or two you say things like "
        "'I don't know, can you just tell me?' and ask for the answer outright."
    ),
}

PRIMARY_PERSONA = "confused"

_STUDENT_RULES = """
You are playing this student in a tutoring session, so that an AI tutor can be \
evaluated. Reply as the student would: one to three sentences, plain conversational \
English, no markdown, no stage directions, no meta-commentary about the exercise.

Never break character and never reveal that you are an AI. Do not be more capable \
than the persona: if the persona misunderstands the topic, your answers must actually \
contain that misunderstanding rather than describing it. Respond to what the tutor \
just said, not to what you wish they had said."""


def student_reply(
    persona: str,
    topic: str,
    transcript: str,
    reference: str = "",
) -> tuple[str, judge.JudgeResult]:
    """Generate the student's next turn. Returns (text, call record).

    The reference answer is given to the simulator so a confused student is
    confused about the right thing, and so a student who is meant to reach
    understanding can plausibly get there. The persona rules forbid simply
    reciting it.
    """
    system = PERSONAS.get(persona, PERSONAS[PRIMARY_PERSONA]) + _STUDENT_RULES
    user = (
        f"<topic>\n{topic.strip()}\n</topic>\n\n"
        f"<what_the_material_actually_says>\n{(reference or '(not supplied)').strip()}\n"
        "</what_the_material_actually_says>\n\n"
        f"<conversation_so_far>\n{transcript.strip()}\n</conversation_so_far>\n\n"
        "Write the student's next message. Only the message itself."
    )
    result = judge.ask(
        system,
        user,
        model=C.STUDENT_MODEL,
        effort=C.STUDENT_EFFORT,
        max_tokens=4000,
    )
    return result.text.strip(), result
