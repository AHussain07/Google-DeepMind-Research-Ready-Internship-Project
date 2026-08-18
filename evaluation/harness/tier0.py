"""Tier 0: everything measurable without a model in the loop.

These are computed in code from the run artefacts. They cost nothing, they are
exactly reproducible, and they are the study's floor: if the judge fails its
calibration check, these are the results that still stand.

The one that matters most is the refusal split. A refusal can come from two
completely different places, and they need completely different fixes:

  * the **similarity gate** fired, so no chunk cleared the threshold and the
    model was never called. That is a retrieval or threshold problem.
  * the model was called, saw the material, and **still declined**. That is a
    prompt or generation problem.

Reporting one refusal rate merges them and makes the finding unactionable.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

CITATION = re.compile(r"\[S(\d+)\]")

# Phrases the tutor's own refusal answer uses. Matching is only ever applied to
# a reply that passed the gate, so a false positive here means a model refusal
# counted as a model refusal, not a gate refusal misattributed.
REFUSAL_MARKERS = ("cannot find", "can't find", "could not find", "do not contain", "don't contain")


def is_gate_refusal(record: dict) -> bool:
    """True when the similarity gate fired and the model was never called.

    Detected by the absence of generation tokens rather than by the answer text:
    the gate returns before generating, so a record with no input tokens is
    definitionally one the model never saw.
    """
    return bool(record.get("refused")) and not record.get("gen_input_tokens")


def is_model_refusal(record: dict) -> bool:
    """True when the model saw retrieved material and declined anyway."""
    if is_gate_refusal(record) or not record.get("gen_input_tokens"):
        return False
    answer = (record.get("answer") or "").lower()
    if CITATION.search(record.get("answer") or ""):
        return False
    return any(marker in answer for marker in REFUSAL_MARKERS)


def citation_metrics(record: dict) -> dict:
    """Do the [Sn] markers resolve, and did they point at retrieved material?

    Validity is whether the marker is inside the range of sources the model was
    actually given. Precision is whether the source it names was in the
    retrieved set for that question, which is the stronger check.
    """
    answer = record.get("answer") or ""
    sources = record.get("sources") or []
    cited = [int(m.group(1)) for m in CITATION.finditer(answer)]
    valid = [n for n in cited if 1 <= n <= len(sources)]

    retrieved_docs = {c.get("document_id") for c in record.get("retrieved") or []}
    cited_docs = {sources[n - 1].get("document_id") for n in valid if n - 1 < len(sources)}
    from_retrieved = cited_docs <= retrieved_docs if cited_docs else True

    return {
        "citations": len(cited),
        "valid_citations": len(valid),
        "has_citation": bool(cited),
        "all_valid": bool(cited) and len(cited) == len(valid),
        "cited_docs_all_retrieved": from_retrieved,
    }


def reply_metrics(record: dict) -> dict:
    """Everything Tier 0 knows about one reply."""
    answer = record.get("answer") or ""
    gate = is_gate_refusal(record)
    model_refusal = is_model_refusal(record)
    return {
        "words": len(answer.split()),
        "gate_refusal": gate,
        "model_refusal": model_refusal,
        "answered": not (gate or model_refusal),
        "retrieved_chunks": len(record.get("retrieved") or []),
        "top1_similarity": round(max((c.get("score", 0.0) for c in record.get("retrieved") or []),
                                     default=0.0), 4),
        **citation_metrics(record),
    }


def retrieval_identity(records_by_mode: dict[str, dict]) -> dict:
    """Did every mode see exactly the same chunks on turn one?

    Verified rather than assumed. Retrieval is deterministic, so this should
    always hold; if it ever does not, the modes were not compared under equal
    conditions and the run is void.
    """
    signatures = {}
    for mode, record in records_by_mode.items():
        chunks = record.get("retrieved") or []
        signatures[mode] = tuple(
            (c.get("document_id"), c.get("location")) for c in chunks
        )
    distinct = set(signatures.values())
    return {
        "identical": len(distinct) <= 1,
        "modes_compared": sorted(signatures),
        "distinct_retrievals": len(distinct),
    }


def dialogue_metrics(dialogue: dict, turn_cap: int) -> dict:
    """Turn counts and censoring for one dialogue.

    A dialogue that used every available turn is **censored**, not failed: the
    exchange was cut off by the cap rather than by reaching its end. Treating
    those as failures penalises whichever mode needs more turns to arrive, which
    is precisely the mode the study is trying to evaluate fairly.
    """
    turns = dialogue.get("turns") or []
    tutor_turns = sum(1 for t in turns if t["role"] == "bot")
    return {
        "tutor_turns": tutor_turns,
        "student_turns": sum(1 for t in turns if t["role"] == "user"),
        "censored": tutor_turns >= turn_cap,
        "ended_because": dialogue.get("ended_because"),
        "tutor_words": sum(len(t["text"].split()) for t in turns if t["role"] == "bot"),
        "student_words": sum(len(t["text"].split()) for t in turns if t["role"] == "user"),
    }


def student_token_share(metrics: dict) -> float:
    """Share of the transcript written by the student.

    Reported per mode because it rises from Direct to Socratic, which means the
    judge's exposure to its own model family is uneven across arms. An uneven
    bias is worse than a uniform one, so it has to be visible.
    """
    total = metrics["tutor_words"] + metrics["student_words"]
    return round(metrics["student_words"] / total, 4) if total else 0.0


def index_integrity(index_dir: Path) -> dict:
    """Size, hash and figure completeness of the frozen index."""
    import hashlib

    chunks_path = index_dir / "chunks.json"
    if not chunks_path.exists():
        return {"present": False}
    chunks = json.loads(chunks_path.read_text(encoding="utf-8"))["chunks"]
    texts = sorted(v["text"] for v in chunks.values())
    return {
        "present": True,
        "chunks": len(chunks),
        "figure_chunks": sum(1 for v in chunks.values() if "[Figure]" in v["text"]),
        "content_sha256_16": hashlib.sha256("".join(texts).encode()).hexdigest()[:16],
    }


def summarise(rows: list[dict]) -> dict:
    """Aggregate Tier 0 across a set of replies, with raw counts kept."""
    n = len(rows)
    if not n:
        return {"n": 0}

    def rate(key):
        c = sum(1 for r in rows if r.get(key))
        return {"pct": round(100 * c / n, 1), "count": c, "total": n,
                "label": f"{100 * c / n:.1f}% ({c}/{n})"}

    answered = [r for r in rows if r["answered"]]
    words = [r["words"] for r in rows]
    out = {
        "n": n,
        "gate_refusal_rate": rate("gate_refusal"),
        "model_refusal_rate": rate("model_refusal"),
        "answered_rate": rate("answered"),
        "words_mean": round(sum(words) / n, 1),
        "words_median": sorted(words)[n // 2],
    }
    if answered:
        m = len(answered)
        cited = sum(1 for r in answered if r["has_citation"])
        valid = sum(1 for r in answered if r["all_valid"])
        retr = sum(1 for r in answered if r["cited_docs_all_retrieved"])
        out["citation_present_rate"] = {"pct": round(100 * cited / m, 1), "count": cited,
                                        "total": m, "label": f"{100 * cited / m:.1f}% ({cited}/{m})"}
        out["citation_all_valid_rate"] = {"pct": round(100 * valid / m, 1), "count": valid,
                                          "total": m, "label": f"{100 * valid / m:.1f}% ({valid}/{m})"}
        out["citation_precision_rate"] = {"pct": round(100 * retr / m, 1), "count": retr,
                                          "total": m, "label": f"{100 * retr / m:.1f}% ({retr}/{m})"}
    return out
