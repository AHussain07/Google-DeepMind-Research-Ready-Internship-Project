"""Answer-quality metrics graded by the Gemini 2.5 Pro judge (different model
from the Flash generator). Two judge calls per answer keep the free-tier cost
down:

  grade_answer   -> faithfulness (supported/total claims), answer relevance,
                    correctness vs the reference, and the list of hallucinated
                    (unsupported) claims, in ONE call.
  context_pr     -> context precision (are the retrieved chunks relevant?) and
                    context recall (does the retrieved context cover the
                    reference answer?), in ONE call.

Every raw judge verdict is returned so the caller can save it to disk. These are
our own implementations; Task 4 cross-checks them against RAGAS and DeepEval
(see ragas_deepeval.py). All judged metrics are MODERATE at best: same provider
as the generator.
"""

from __future__ import annotations

from . import judge

_GRADE_SYS = """You are a strict grader of a study tutor's answer. You are given the QUESTION,
the retrieved SOURCES the tutor was allowed to use, the tutor's ANSWER, and a REFERENCE answer.

Do four things:
1. FAITHFULNESS: break the ANSWER into discrete factual claims (ignore questions posed to the
   student, study advice, hedges and citation markers). For each claim decide if it is supported
   by the SOURCES. A claim is supported only if the SOURCES state it or it clearly follows.
2. HALLUCINATIONS: list any claims NOT supported by the SOURCES.
3. RELEVANCE: rate 0.0-1.0 how directly the ANSWER addresses the QUESTION.
4. CORRECTNESS: compare the ANSWER to the REFERENCE and output one of "correct",
   "partially_correct", "incorrect".

Respond with strict JSON only:
{"claims_total": <int>, "claims_supported": <int>, "hallucinated_claims": ["..."],
 "relevance": <float 0..1>, "correctness": "correct|partially_correct|incorrect"}"""

_CTX_SYS = """You assess retrieval quality for a question-answering system. You are given the
QUESTION, a REFERENCE answer, and a numbered list of retrieved CONTEXT chunks.

1. CONTEXT PRECISION: for each chunk, is it relevant to answering the QUESTION? (true/false)
2. CONTEXT RECALL: break the REFERENCE answer into key facts; for each, is it supported by at
   least one of the CONTEXT chunks? (true/false)

Respond with strict JSON only:
{"chunk_relevant": [true, false, ...], "reference_facts_total": <int>,
 "reference_facts_covered": <int>}"""


def grade_answer(question: str, answer: str, context: str, reference: str) -> dict:
    up = (f"QUESTION:\n{question}\n\nSOURCES:\n{context}\n\nANSWER:\n{answer}\n\n"
          f"REFERENCE:\n{reference or '(none provided)'}")
    res = judge.ask(_GRADE_SYS, up)
    data = judge.parse_json(res.text)
    total = int(data.get("claims_total", 0) or 0)
    supported = int(data.get("claims_supported", 0) or 0)
    supported = min(supported, total)
    faith = (supported / total) if total else None
    correctness = data.get("correctness", "incorrect")
    return {
        "faithfulness": round(faith, 4) if faith is not None else None,
        "claims_total": total, "claims_supported": supported,
        "hallucinated_claims": data.get("hallucinated_claims", []) or [],
        "hallucinated": bool(data.get("hallucinated_claims")),
        "relevance": round(float(data.get("relevance", 0.0)), 4),
        "correctness": correctness,
        "correct": correctness == "correct",
        "_raw": res.text, "_judge_tokens": {"in": res.input_tokens, "out": res.output_tokens},
    }


def context_pr(question: str, contexts: list[str], reference: str) -> dict:
    numbered = "\n\n".join(f"[{i + 1}] {c}" for i, c in enumerate(contexts))
    up = f"QUESTION:\n{question}\n\nREFERENCE:\n{reference or '(none)'}\n\nCONTEXT:\n{numbered}"
    res = judge.ask(_CTX_SYS, up)
    data = judge.parse_json(res.text)
    rel = data.get("chunk_relevant", []) or []
    precision = (sum(1 for r in rel if r) / len(rel)) if rel else None
    ftot = int(data.get("reference_facts_total", 0) or 0)
    fcov = int(data.get("reference_facts_covered", 0) or 0)
    recall = (min(fcov, ftot) / ftot) if ftot else None
    return {
        "context_precision": round(precision, 4) if precision is not None else None,
        "context_recall": round(recall, 4) if recall is not None else None,
        "reference_facts_total": ftot, "reference_facts_covered": min(fcov, ftot),
        "_raw": res.text, "_judge_tokens": {"in": res.input_tokens, "out": res.output_tokens},
    }
