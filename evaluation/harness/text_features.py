"""Local, LLM-free text features for the mode comparison (Task 7): response
length, question-to-statement ratio, reading level, and citation accuracy."""

from __future__ import annotations

import re

_SENT_SPLIT = re.compile(r"[.!?]+(?:\s|$)")
_CITE = re.compile(r"\[S(\d+)\]")


def word_count(text: str) -> int:
    return len(text.split())


def sentences(text: str) -> list[str]:
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+", text.strip()) if s.strip()]


def question_to_statement_ratio(text: str) -> float:
    sents = sentences(text)
    if not sents:
        return 0.0
    q = sum(1 for s in sents if s.endswith("?"))
    stmt = max(len(sents) - q, 1)
    return round(q / stmt, 3)


def question_count(text: str) -> int:
    return sum(1 for s in sentences(text) if s.endswith("?"))


def reading_level(text: str) -> dict:
    """Flesch-Kincaid grade + Flesch reading ease via textstat when available;
    otherwise a words-per-sentence proxy, clearly labelled."""
    try:
        import textstat

        return {"flesch_kincaid_grade": round(textstat.flesch_kincaid_grade(text), 2),
                "flesch_reading_ease": round(textstat.flesch_reading_ease(text), 2),
                "method": "textstat"}
    except Exception:
        sents = sentences(text) or [text]
        wps = word_count(text) / len(sents)
        return {"words_per_sentence": round(wps, 2), "method": "proxy (textstat not installed)"}


def citations(text: str) -> list[int]:
    return [int(m.group(1)) for m in _CITE.finditer(text)]


def citation_accuracy(text: str, n_sources: int) -> dict:
    """A citation is valid when its [Sn] index is within the range of sources
    that were actually supplied."""
    cited = citations(text)
    valid = [c for c in cited if 1 <= c <= n_sources]
    return {"cited": len(cited), "valid": len(valid),
            "has_citation": bool(cited),
            "all_valid": len(cited) == len(valid) and bool(cited)}
