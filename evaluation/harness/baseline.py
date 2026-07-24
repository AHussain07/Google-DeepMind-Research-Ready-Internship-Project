"""A minimal RAG baseline for the core research comparison (Task 8).

Same retrieval as the tutor (same index, same top-k), but a plain
question-answering prompt: no pedagogical mode, no citations, no confidence
score, and NO refusal logic - it always answers from whatever was retrieved,
even for out-of-scope questions. This isolates what the full tutor's extra
machinery (modes, citations, confidence, the similarity gate) actually buys.
"""

from __future__ import annotations

import time

from . import config as C
from . import instrumented
from .pipeline import PipelineRecord, StageTimings

BASELINE_SYSTEM = """You are a question-answering assistant. Answer the user's question using the
provided sources. Be concise and accurate."""


def run(question: str, document_ids: list | None = None) -> PipelineRecord:
    """Plain retrieve-then-answer. No threshold gate, no citations, no
    confidence. Returns a PipelineRecord for comparability with the tutor."""
    from app.services import embeddings
    from app.services.store import get_vector_store

    t = StageTimings()
    t0 = time.perf_counter()

    s = time.perf_counter()
    vec = embeddings.embed_texts([question])[0]
    t.embed_s = time.perf_counter() - s

    s = time.perf_counter()
    chunks = get_vector_store().search(vec, C.DEFAULT.top_k, document_ids)
    t.retrieve_s = time.perf_counter() - s

    retrieved = [{"location": c["location"], "document_id": c["document_id"],
                  "score": float(c["score"]), "text": c["text"]} for c in chunks]

    # No refusal gate: the baseline answers regardless of similarity.
    context = "\n\n".join(f"({c['location']}) {c['text']}" for c in chunks) or "(no sources retrieved)"
    user_prompt = f"SOURCES:\n{context}\n\nQUESTION:\n{question}"

    s = time.perf_counter()
    gen = instrumented.generate_stream(BASELINE_SYSTEM, user_prompt,
                                       temperature=C.DEFAULT.gen_temperature)
    t.generate_s = time.perf_counter() - s
    t.ttft_s = gen.ttft_s
    t.end_to_end_s = time.perf_counter() - t0

    return PipelineRecord(
        question=question, approach="baseline", refused=False, answer=gen.text,
        sources=[], confidence=None, retrieval_strength=None, retrieved=retrieved,
        context=context, timings=t,
        gen_input_tokens=gen.input_tokens, gen_output_tokens=gen.output_tokens,
    )
