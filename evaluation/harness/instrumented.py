"""Instrumented Gemini calls that capture what production discards.

The app's llm.generate() returns only text, so it cannot report tokens, cost
or time-to-first-token. Rather than edit production code mid-measurement (a
ground rule), this module makes the same Gemini call through the same client
and captures usage_metadata and timing. It is used only by the evaluation
suite; the system under test is never modified.
"""

from __future__ import annotations

import time
from collections.abc import Iterator
from dataclasses import dataclass, field

from . import config as C


@dataclass
class LLMResult:
    text: str
    input_tokens: int
    output_tokens: int
    total_tokens: int
    model: str
    temperature: float
    # timings in seconds
    total_s: float
    ttft_s: float | None = None  # only meaningful for streamed calls
    stage_timings: dict = field(default_factory=dict)

    def cost_usd(self) -> float:
        price = C.PRICING_USD_PER_MTOK.get(self.model)
        if not price:
            return 0.0
        return (
            self.input_tokens / 1e6 * price["input"]
            + self.output_tokens / 1e6 * price["output"]
        )

    def cost_gbp(self) -> float:
        return self.cost_usd() * C.USD_TO_GBP


def _client():
    from app.services import llm

    return llm._get_client()


def _usage(response) -> tuple[int, int, int]:
    u = getattr(response, "usage_metadata", None)
    if u is None:
        return 0, 0, 0
    pt = getattr(u, "prompt_token_count", 0) or 0
    ct = getattr(u, "candidates_token_count", 0) or 0
    tt = getattr(u, "total_token_count", 0) or (pt + ct)
    return pt, ct, tt


def generate(
    system_prompt: str,
    user_prompt: str,
    model: str = C.GEMINI_GEN_MODEL,
    temperature: float = 0.2,
    json_output: bool = False,
) -> LLMResult:
    """Non-streamed call. Captures tokens and total wall-clock time."""
    from google.genai import types

    client = _client()
    start = time.perf_counter()
    response = client.models.generate_content(
        model=model,
        contents=user_prompt,
        config=types.GenerateContentConfig(
            system_instruction=system_prompt,
            temperature=temperature,
            response_mime_type="application/json" if json_output else None,
        ),
    )
    total_s = time.perf_counter() - start
    pt, ct, tt = _usage(response)
    return LLMResult(
        text=(response.text or "").strip(),
        input_tokens=pt,
        output_tokens=ct,
        total_tokens=tt,
        model=model,
        temperature=temperature,
        total_s=total_s,
    )


def generate_stream(
    system_prompt: str,
    user_prompt: str,
    model: str = C.GEMINI_GEN_MODEL,
    temperature: float = 0.2,
) -> LLMResult:
    """Streamed call. Captures time-to-first-token as well as total time, and
    usage from the final chunk that carries it."""
    from google.genai import types

    client = _client()
    pieces: list[str] = []
    ttft: float | None = None
    pt = ct = tt = 0

    start = time.perf_counter()
    stream = client.models.generate_content_stream(
        model=model,
        contents=user_prompt,
        config=types.GenerateContentConfig(
            system_instruction=system_prompt,
            temperature=temperature,
        ),
    )
    for chunk in stream:
        if chunk.text:
            if ttft is None:
                ttft = time.perf_counter() - start
            pieces.append(chunk.text)
        # usage_metadata typically arrives on the final chunk
        u = getattr(chunk, "usage_metadata", None)
        if u is not None:
            cpt, cct, ctt = _usage(chunk)
            pt, ct, tt = cpt or pt, cct or ct, ctt or tt
    total_s = time.perf_counter() - start

    return LLMResult(
        text="".join(pieces).strip(),
        input_tokens=pt,
        output_tokens=ct,
        total_tokens=tt,
        model=model,
        temperature=temperature,
        total_s=total_s,
        ttft_s=ttft,
    )
