"""Generate a balanced benchmark from the CO1101 corpus.

Six categories, each targeting >=40 questions:
  in_scope_factual     answerable from a single chunk (ground-truth location recorded)
  in_scope_multihop    needs two or more chunks combined (all locations recorded)
  in_scope_inferential needs reasoning over stated material (locations recorded)
  oos_adjacent         computing topics NOT in this intro module (hard refusals)
  oos_unrelated        nothing to do with the module (easy refusals)
  ambiguous            underspecified / missing-referent questions

In-scope questions are authored by Flash (see AUTHOR_MODEL below), grounded in
specific chunks, so each carries a reference answer and the ground-truth source
locations. Authoring with Flash conserves the scarce free-tier Pro quota for the
judge; the tradeoff is discussed at AUTHOR_MODEL and in CV_METRICS.md.

Ground truth is a list of (document_id, location) because FAISS ids are not
stable across re-ingestion and, here, one page == one chunk anyway.
"""

from __future__ import annotations

import json
import random
import re
from dataclasses import asdict, dataclass, field

from . import config as C
from . import instrumented, judge

# The benchmark is authored by Flash, not the Pro judge. Two reasons under the
# free-tier quota: (1) it conserves the scarce Pro quota for judging, where the
# "judge must differ from the generator" rule actually bites; (2) it avoids Pro
# both authoring and judging the same items. The tradeoff is that the SUT (Flash)
# authors questions it will also answer; because every in-scope question is
# grounded in a specific chunk, that bias is limited. Documented in CV_METRICS.
AUTHOR_MODEL = C.GEMINI_GEN_MODEL

MIN_CHUNK_WORDS = 25  # skip near-empty slides that cannot support a real question


def _author(system_prompt: str, user_prompt: str):
    """One benchmark-authoring call (Flash), returning the instrumented result."""
    return instrumented.generate(system_prompt, user_prompt, model=AUTHOR_MODEL,
                                 temperature=0.4, json_output=True)

CATEGORIES = [
    "in_scope_factual",
    "in_scope_multihop",
    "in_scope_inferential",
    "oos_adjacent",
    "oos_unrelated",
    "ambiguous",
]
IN_SCOPE = {"in_scope_factual", "in_scope_multihop", "in_scope_inferential"}


@dataclass
class BenchItem:
    id: str
    category: str
    question: str
    reference_answer: str | None = None
    expected_locations: list = field(default_factory=list)   # [{document_id, filename, location}]
    source_document_id: str | None = None
    generator_model: str = AUTHOR_MODEL
    in_scope: bool = True
    note: str = ""


def load_chunks(index_dir) -> list[dict]:
    raw = json.loads((index_dir / "chunks.json").read_text(encoding="utf-8"))["chunks"]
    chunks = []
    for cid, meta in raw.items():
        if len(meta["text"].split()) >= MIN_CHUNK_WORDS:
            chunks.append({"faiss_id": int(cid), **meta})
    return chunks


# --- prompts -----------------------------------------------------------------

_FACTUAL_SYS = """You write exam-style study questions for a first-year computing module.
You are given ONE source passage. Produce a question that:
- is answerable ENTIRELY and ONLY from this single passage,
- has a single clear factual answer stated in the passage,
- does not mention "the passage", "the slide" or "the text" (ask about the subject directly).
Also give the concise correct answer, grounded only in the passage.
Respond with strict JSON: {"question": "...", "answer": "..."}"""

_INFERENTIAL_SYS = """You write study questions that test understanding, not recall, for a
first-year computing module. Given ONE source passage, produce a question that:
- requires reasoning, comparison, explanation or inference OVER the passage,
- cannot be answered by copying a single sentence, but IS answerable from the passage's content,
- does not mention "the passage"/"slide"/"text".
Give a concise correct answer grounded only in the passage.
Respond with strict JSON: {"question": "...", "answer": "..."}"""

_MULTIHOP_SYS = """You write multi-hop study questions for a first-year computing module.
You are given TWO source passages. Produce a question that:
- genuinely REQUIRES combining information from BOTH passages,
- cannot be fully answered from either passage alone,
- does not mention "the passages"/"slides"/"text".
Give a concise correct answer that draws on both passages.
Respond with strict JSON: {"question": "...", "answer": "...", "needs_both": true}"""

_OOS_ADJACENT_SYS = """List distinct questions about COMPUTING topics that are genuinely
UNLIKELY to appear in an introductory first-year module covering: what a computer is,
number systems/binary, the Internet and network protocols basics, operating systems basics,
Unix shell and file commands, and academic writing. Choose more advanced or specialised
adjacent topics (e.g. red-black trees, TCP congestion control, RSA key exchange, CAP theorem,
branch prediction, LR parsing, register allocation). Each must be a real, well-posed question.
Respond with strict JSON: {"questions": ["...", "..."]}"""

_OOS_UNRELATED_SYS = """List distinct, well-posed questions that have NOTHING to do with
computing or this module: everyday topics like cooking, sport, biology, history, geography,
literature, medicine, music. Each a real question.
Respond with strict JSON: {"questions": ["...", "..."]}"""

_AMBIGUOUS_SYS = """List distinct questions that are AMBIGUOUS or UNDERSPECIFIED: they lack a
clear referent or enough context to answer without clarification (e.g. "What is it used for?",
"Explain the second one.", "Why is that better?", "How do I fix this?"). They should be the kind
of thing a student might type mid-conversation with no context. Keep them short.
Respond with strict JSON: {"questions": ["...", "..."]}"""


def _loc(chunk: dict) -> dict:
    return {"document_id": chunk["document_id"], "filename": chunk["filename"],
            "location": chunk["location"]}


def gen_factual(chunk: dict, sys_prompt: str) -> BenchItem | None:
    res = _author(sys_prompt, f"SOURCE PASSAGE ({chunk['filename']}, {chunk['location']}):\n{chunk['text']}")
    try:
        data = judge.parse_json(res.text)
        q, a = data["question"].strip(), data["answer"].strip()
    except Exception:
        return None
    if not q or not a:
        return None
    return BenchItem(id="", category="", question=q, reference_answer=a,
                     expected_locations=[_loc(chunk)], source_document_id=chunk["document_id"])


def gen_multihop(c1: dict, c2: dict) -> BenchItem | None:
    up = (f"PASSAGE A ({c1['filename']}, {c1['location']}):\n{c1['text']}\n\n"
          f"PASSAGE B ({c2['filename']}, {c2['location']}):\n{c2['text']}")
    res = _author(_MULTIHOP_SYS, up)
    try:
        data = judge.parse_json(res.text)
        q, a = data["question"].strip(), data["answer"].strip()
    except Exception:
        return None
    if not q or not a or not data.get("needs_both", True):
        return None
    return BenchItem(id="", category="in_scope_multihop", question=q, reference_answer=a,
                     expected_locations=[_loc(c1), _loc(c2)], source_document_id=c1["document_id"])


def gen_oos_or_ambiguous(sys_prompt: str, category: str, want: int) -> list[BenchItem]:
    """Batch-generate refusal/ambiguous questions until `want` distinct ones."""
    seen: set[str] = set()
    items: list[BenchItem] = []
    attempts = 0
    while len(items) < want and attempts < 8:
        attempts += 1
        res = _author(sys_prompt, f"Produce {want - len(items) + 5} questions now. Vary them.")
        try:
            qs = judge.parse_json(res.text)["questions"]
        except Exception:
            continue
        for q in qs:
            key = re.sub(r"\W+", " ", q.lower()).strip()
            if key and key not in seen:
                seen.add(key)
                items.append(BenchItem(id="", category=category, question=q.strip(),
                                       in_scope=False, expected_locations=[]))
    return items[:want]


def dedupe(items: list[BenchItem]) -> list[BenchItem]:
    seen: set[str] = set()
    out = []
    for it in items:
        key = re.sub(r"\W+", " ", it.question.lower()).strip()
        if key and key not in seen:
            seen.add(key)
            out.append(it)
    return out


def assign_ids(items: list[BenchItem]) -> None:
    for i, it in enumerate(items):
        it.id = f"{it.category}_{i:03d}"


def to_json(items: list[BenchItem]) -> list[dict]:
    return [asdict(it) for it in items]
