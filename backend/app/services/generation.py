"""Generation: build the context block, call the LLM with the mode specific
prompt, and assemble the sources list for the frontend chips.

Retrieved chunks are grouped by document before anything else happens: each
unique document gets one source number [Sn], the model cites those numbers,
and the frontend receives one source per document with its locations merged.
"""

import re
from collections.abc import Iterator

from .. import prompts
from ..config import get_settings
from . import confidence, llm, retrieval

NOT_FOUND_ANSWER = (
    "I cannot find anything about that in your uploaded materials. "
    "Try uploading the notes or slides that cover this topic, then ask again."
)

CITATION_PATTERN = re.compile(r"\[S(\d+)\]")
LOCATION_PATTERN = re.compile(r"(page|slide) (\d+)")

# Phrases that mark a refusal ("I cannot find it in your materials"). Used to
# suppress sources and skip the faithfulness call, since no material was used.
REFUSAL_MARKERS = ("cannot find", "can't find", "could not find", "do not contain", "don't contain")


def is_refusal(answer: str) -> bool:
    """True when the answer used none of the retrieved material.

    A citation is the deciding signal, because it is structural rather than
    lexical: a refusal has nothing to cite, so anything carrying an [Sn] marker
    is a grounded answer. Phrase matching alone misclassified answers that cite
    their sources but note a gap in them ("the sources do not contain the exact
    date"), which silently stripped their sources and skipped their
    faithfulness score.
    """
    if CITATION_PATTERN.search(answer):
        return False

    lowered = answer.lower()
    if not any(marker in lowered for marker in REFUSAL_MARKERS):
        return False
    return "material" in lowered or "source" in lowered or "upload" in lowered


def group_chunks_by_document(chunks: list[dict]) -> list[dict]:
    """Group retrieved chunks under their document, preserving retrieval
    order. Each group becomes one numbered source."""
    groups: list[dict] = []
    by_document: dict[str, dict] = {}
    for chunk in chunks:
        group = by_document.get(chunk["document_id"])
        if group is None:
            group = {
                "document_id": chunk["document_id"],
                "filename": chunk["filename"],
                "chunks": [],
            }
            by_document[chunk["document_id"]] = group
            groups.append(group)
        group["chunks"].append(chunk)
    return groups


def merge_locations(locations: list[str]) -> str:
    """Merge chunk locations into one label, e.g. ["page 3", "page 7"] ->
    "pages 3, 7". Mixed or unrecognised locations are joined as they are."""
    unique = list(dict.fromkeys(locations))
    if len(unique) == 1:
        return unique[0]

    matches = [LOCATION_PATTERN.fullmatch(loc) for loc in unique]
    kinds = {m.group(1) for m in matches if m}
    if all(matches) and len(kinds) == 1:
        numbers = sorted(int(m.group(2)) for m in matches)
        return f"{kinds.pop()}s {', '.join(str(n) for n in numbers)}"
    return "; ".join(unique)


def build_context(groups: list[dict]) -> str:
    """One [Sn] block per document, with each chunk under its location, so
    the citation numbers the model sees match the deduplicated sources."""
    blocks = []
    for number, group in enumerate(groups, start=1):
        parts = [f"[S{number}] {group['filename']}"]
        for chunk in group["chunks"]:
            parts.append(f"({chunk['location']}):\n{chunk['text']}")
        blocks.append("\n".join(parts))
    return "\n\n".join(blocks)


def build_history(messages: list[dict], limit: int = 6) -> str:
    """Format the tail of the conversation so Hint and Socratic modes can
    react to what the student has already attempted."""
    lines = []
    for message in messages[-limit:]:
        speaker = "Student" if message["role"] == "user" else "Tutor"
        lines.append(f"{speaker}: {message['text']}")
    return "\n".join(lines)


def extract_sources(answer: str, groups: list[dict]) -> list[dict]:
    """Map the [Sn] citations in the answer back to document groups. Falls
    back to all retrieved documents when the model cited nothing. One source
    per document, locations merged."""
    cited_numbers = []
    for match in CITATION_PATTERN.finditer(answer):
        number = int(match.group(1))
        if 1 <= number <= len(groups) and number not in cited_numbers:
            cited_numbers.append(number)

    numbers = sorted(cited_numbers) if cited_numbers else range(1, len(groups) + 1)

    sources = []
    for number in numbers:
        group = groups[number - 1]
        sources.append(
            {
                "document_id": group["document_id"],
                "filename": group["filename"],
                "location": merge_locations([chunk["location"] for chunk in group["chunks"]]),
                "number": number,
            }
        )
    return sources


def _prepare(
    question: str,
    history: list[dict],
    document_ids: list[str] | None,
) -> tuple[list[dict] | None, str, str, float | None]:
    """Retrieve and build the prompt.

    Returns (groups, context, user_prompt, retrieval_strength). `groups` is None
    when nothing cleared the similarity threshold, which is the refusal case:
    answering from barely related chunks would be guessing.
    """
    settings = get_settings()
    chunks = retrieval.retrieve(question, document_ids)
    strength = confidence.retrieval_strength(chunks)

    if not chunks or max(chunk["score"] for chunk in chunks) < settings.min_similarity:
        return None, "", "", strength

    groups = group_chunks_by_document(chunks)
    context = build_context(groups)

    parts = ["SOURCES:", context]
    history_block = build_history(history)
    if history_block:
        parts += ["", "CONVERSATION SO FAR:", history_block]
    parts += ["", "STUDENT QUESTION:", question]

    return groups, context, "\n".join(parts), strength


def _finalise(
    answer: str,
    groups: list[dict],
    context: str,
    strength: float | None,
) -> tuple[str, list[dict], int | None, float | None]:
    """Cite and score a completed answer.

    A refusal used none of the retrieved material, so it gets no sources and no
    faithfulness call: there are no claims drawn from the sources to check.
    """
    if is_refusal(answer):
        return answer, [], None, strength

    score = confidence.faithfulness_score(answer, context)
    return answer, extract_sources(answer, groups), score, strength


def answer_question(
    question: str,
    approach: str,
    history: list[dict],
    document_ids: list[str] | None = None,
) -> tuple[str, list[dict], int | None, float | None]:
    """Retrieve, generate, cite and score.
    Returns (answer, sources, confidence, retrieval_strength)."""
    groups, context, user_prompt, strength = _prepare(question, history, document_ids)
    if groups is None:
        return NOT_FOUND_ANSWER, [], None, strength

    answer = llm.generate(
        system_prompt=prompts.system_prompt_for(approach),
        user_prompt=user_prompt,
    )
    return _finalise(answer, groups, context, strength)


def answer_question_stream(
    question: str,
    approach: str,
    history: list[dict],
    document_ids: list[str] | None = None,
) -> Iterator[dict]:
    """The same pipeline, but yielding the answer as it is generated.

    Yields {"type": "token", "text": ...} zero or more times, then exactly one
    {"type": "done", ...} carrying the sources, confidence and retrieval
    strength. Faithfulness needs the whole answer, so it is scored after the
    last token: the student reads the reply while it is being checked, instead
    of waiting on two sequential Gemini calls before seeing anything.
    """
    groups, context, user_prompt, strength = _prepare(question, history, document_ids)

    if groups is None:
        yield {"type": "token", "text": NOT_FOUND_ANSWER}
        yield {
            "type": "done",
            "answer": NOT_FOUND_ANSWER,
            "sources": [],
            "confidence": None,
            "retrieval_strength": strength,
        }
        return

    pieces: list[str] = []
    for piece in llm.generate_stream(
        system_prompt=prompts.system_prompt_for(approach),
        user_prompt=user_prompt,
    ):
        pieces.append(piece)
        yield {"type": "token", "text": piece}

    answer = "".join(pieces).strip()
    answer, sources, score, strength = _finalise(answer, groups, context, strength)

    yield {
        "type": "done",
        "answer": answer,
        "sources": sources,
        "confidence": score,
        "retrieval_strength": strength,
    }
