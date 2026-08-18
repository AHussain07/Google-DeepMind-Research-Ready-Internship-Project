"""A stage-by-stage instrumented copy of the tutor pipeline.

It reuses the application's own functions for every step (retrieval, threshold
gate, prompt construction, mode prompts, citation extraction, faithfulness) so
what is measured is the real system. The only substitution is the LLM call,
which goes through harness.instrumented instead of app.services.llm so that
tokens and time-to-first-token can be captured. Production code is untouched.

The seams, matching the plan:
    embed -> retrieve -> refusal gate -> prompt build -> generate -> post-process

Two things wrap that pipeline, both there because the Gemini key is on the free
tier and a day only buys about 20 answers:

  * every generated answer is written to the answer cache and read back on
    later passes, so a study collected over a week is collected exactly once;
  * a Budget is claimed before the generate call, so a run stops cleanly on an
    exhausted quota instead of dying on a 429 with a half-answered question.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

from . import answer_cache, instrumented
from . import config as C
from .budget import Budget


@dataclass
class StageTimings:
    embed_s: float = 0.0
    retrieve_s: float = 0.0
    prompt_s: float = 0.0
    generate_s: float = 0.0
    ttft_s: float | None = None
    post_s: float = 0.0
    end_to_end_s: float = 0.0


@dataclass
class PipelineRecord:
    question: str
    approach: str
    refused: bool
    answer: str
    sources: list = field(default_factory=list)
    confidence: int | None = None
    retrieval_strength: float | None = None
    retrieved: list = field(default_factory=list)  # [{location, document_id, score, text}]
    context: str = ""  # the assembled [Sn] context block the model saw
    timings: StageTimings = field(default_factory=StageTimings)
    gen_input_tokens: int = 0
    gen_output_tokens: int = 0
    faith_input_tokens: int = 0
    faith_output_tokens: int = 0
    gen_model: str = C.GEMINI_GEN_MODEL
    # True when this record came off disk rather than the API. Timings from a
    # cached record are the ones measured when it was first generated, so the
    # latency task ignores cached records entirely.
    from_cache: bool = False
    # Hash of the system prompt that produced the answer, so an edit to a mode
    # prompt invalidates the cached answers it wrote.
    prompt_hash: str = ""

    def total_input_tokens(self) -> int:
        return self.gen_input_tokens + self.faith_input_tokens

    def total_output_tokens(self) -> int:
        return self.gen_output_tokens + self.faith_output_tokens

    def cost_usd(self) -> float:
        price = C.PRICING_USD_PER_MTOK[self.gen_model]
        return (
            self.total_input_tokens() / 1e6 * price["input"]
            + self.total_output_tokens() / 1e6 * price["output"]
        )

    def cost_gbp(self) -> float:
        return self.cost_usd() * C.USD_TO_GBP

    def as_dict(self) -> dict:
        d = self.__dict__.copy()
        d["timings"] = self.timings.__dict__
        d["cost_gbp"] = round(self.cost_gbp(), 8)
        d["cost_usd"] = round(self.cost_usd(), 8)
        return d


def _from_cached(payload: dict) -> PipelineRecord:
    """Rebuild a record from its cached JSON."""
    data = {k: v for k, v in payload.items() if k in PipelineRecord.__dataclass_fields__}
    timings = data.pop("timings", None)
    record = PipelineRecord(**data)
    if isinstance(timings, dict):
        record.timings = StageTimings(**timings)
    record.from_cache = True
    return record


def run(
    question: str,
    approach: str = "direct",
    history: list | None = None,
    document_ids: list | None = None,
    score_faithfulness: bool = False,
    stream: bool = True,
    budget: Budget | None = None,
    use_cache: bool = True,
) -> PipelineRecord:
    """Run one question through the instrumented pipeline and return a record
    with per-stage timings, tokens and the final answer/sources/confidence.

    `score_faithfulness` defaults to False here, unlike production: the second
    Gemini call doubles the cost of every answer, and the study grades
    groundedness with the Claude judge instead. Turn it on for the tasks that
    are specifically measuring the shipped confidence badge.

    Raises BudgetExhausted (before spending anything) when `budget` has no
    calls left. Cached answers are returned without touching the budget.
    """
    from app import prompts
    from app.services import confidence, embeddings, generation
    from app.services.store import get_vector_store

    history = history or []
    settings_top_k = C.DEFAULT.top_k
    min_similarity = C.DEFAULT.min_similarity

    # The prompt is resolved first so its hash can key the cache: an edit to a
    # mode prompt has to invalidate the answers that prompt wrote.
    system_prompt = prompts.system_prompt_for(approach)
    prompt_hash = answer_cache.prompt_fingerprint(system_prompt)
    cache_key = answer_cache.key(question, approach, prompt_hash, history=history)

    if use_cache:
        cached = answer_cache.load(cache_key)
        if cached is not None:
            return _from_cached(cached)

    t = StageTimings()
    t0 = time.perf_counter()

    # -- embed -----------------------------------------------------------------
    s = time.perf_counter()
    query_vec = embeddings.embed_texts([question])[0]
    t.embed_s = time.perf_counter() - s

    # -- retrieve --------------------------------------------------------------
    s = time.perf_counter()
    vectors = get_vector_store()
    chunks = vectors.search(query_vec, settings_top_k, document_ids)
    t.retrieve_s = time.perf_counter() - s

    strength = confidence.retrieval_strength(chunks)
    retrieved = [
        {"location": c["location"], "document_id": c["document_id"],
         "score": float(c["score"]), "text": c["text"]}
        for c in chunks
    ]

    # -- refusal gate ----------------------------------------------------------
    refuse = (not chunks) or max(c["score"] for c in chunks) < min_similarity
    if refuse:
        # A gated refusal never reaches the model, so it costs no quota. It is
        # still cached: the study reads the same record on every later pass.
        t.end_to_end_s = time.perf_counter() - t0
        record = PipelineRecord(
            question=question, approach=approach, refused=True,
            answer=generation.NOT_FOUND_ANSWER, sources=[], confidence=None,
            retrieval_strength=strength, retrieved=retrieved, timings=t,
            prompt_hash=prompt_hash,
        )
        if use_cache:
            answer_cache.save(cache_key, record.as_dict())
        return record

    # -- prompt build ----------------------------------------------------------
    s = time.perf_counter()
    groups = generation.group_chunks_by_document(chunks)
    context = generation.build_context(groups)
    parts = ["SOURCES:", context]
    history_block = generation.build_history(history)
    if history_block:
        parts += ["", "CONVERSATION SO FAR:", history_block]
    parts += ["", "STUDENT QUESTION:", question]
    user_prompt = "\n".join(parts)
    t.prompt_s = time.perf_counter() - s

    # -- generate --------------------------------------------------------------
    # Claim the quota before spending it. Claiming afterwards would mean a run
    # discovers it is out of budget only once the call it could not afford has
    # already been made.
    if budget is not None:
        budget.take(1 + (1 if score_faithfulness else 0), what=f"{approach} answer")

    s = time.perf_counter()
    if stream:
        gen = instrumented.generate_stream(system_prompt, user_prompt,
                                            temperature=C.DEFAULT.gen_temperature)
    else:
        gen = instrumented.generate(system_prompt, user_prompt,
                                    temperature=C.DEFAULT.gen_temperature)
    t.generate_s = time.perf_counter() - s
    t.ttft_s = gen.ttft_s
    answer = gen.text

    # -- post-process (citations + faithfulness) -------------------------------
    s = time.perf_counter()
    rec = PipelineRecord(
        question=question, approach=approach, refused=False, answer=answer,
        retrieval_strength=strength, retrieved=retrieved, context=context, timings=t,
        gen_input_tokens=gen.input_tokens, gen_output_tokens=gen.output_tokens,
        prompt_hash=prompt_hash,
    )
    if generation.is_refusal(answer):
        rec.refused = True
        rec.sources = []
    else:
        rec.sources = generation.extract_sources(answer, groups)
        if score_faithfulness:
            faith = instrumented.generate(
                system_prompt=prompts.FAITHFULNESS_PROMPT,
                user_prompt=f"SOURCES:\n{context}\n\nANSWER:\n{answer}",
                temperature=C.DEFAULT.faithfulness_temperature,
                json_output=True,
            )
            rec.faith_input_tokens = faith.input_tokens
            rec.faith_output_tokens = faith.output_tokens
            parsed = confidence._parse_verdict(faith.text)
            if parsed and parsed[1] > 0:
                rec.confidence = round(100 * parsed[0] / parsed[1])
    t.post_s = time.perf_counter() - s
    t.end_to_end_s = time.perf_counter() - t0

    # Written before the caller sees it, so an answer survives whatever the
    # caller does next: a crash, a 429 on the following question, or the run
    # simply ending because the day's quota is gone.
    if use_cache:
        answer_cache.save(cache_key, rec.as_dict())
    return rec
