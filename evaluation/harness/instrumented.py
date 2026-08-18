"""Instrumented Gemini calls that capture what production discards.

The app's llm.generate() returns only text, so it cannot report tokens, cost
or time-to-first-token. Rather than edit production code mid-measurement (a
ground rule), this module makes the same Gemini call through the same client
and captures usage_metadata and timing. It is used only by the evaluation
suite; the system under test is never modified.
"""

from __future__ import annotations

import os
import random
import re
import threading
import time
from dataclasses import dataclass, field

from . import config as C

# --- Rate limiting -----------------------------------------------------------
# The configured Gemini key is on the free tier (measured: 5 requests/minute for
# gemini-2.5-flash). Without throttling, anything past ~2 queries/minute 429s.
# A single global limiter paces all Gemini traffic in the process, and 429s are
# retried honouring the server's retryDelay. The judge runs on Anthropic and is
# not paced by this. Override the ceiling with EVAL_MAX_RPM once billing raises
# the real limit.
_MAX_RPM = int(os.environ.get("EVAL_MAX_RPM", "5"))
_MIN_INTERVAL = 60.0 / _MAX_RPM if _MAX_RPM > 0 else 0.0
_rate_lock = threading.Lock()
_last_call = [0.0]

_RETRY_RE = re.compile(r"retryDelay['\"]?:\s*['\"]?(\d+(?:\.\d+)?)s")


def _throttle() -> None:
    if _MIN_INTERVAL <= 0:
        return
    with _rate_lock:
        wait = _MIN_INTERVAL - (time.perf_counter() - _last_call[0])
        if wait > 0:
            time.sleep(wait)
        _last_call[0] = time.perf_counter()


# Transport failures carry no status code, so they are matched by exception
# type rather than message: a dropped connection mid-run is as transient as a
# 503 and just as worth retrying.
_TRANSIENT_TYPES = (
    "RemoteProtocolError", "ConnectError", "ConnectTimeout", "ReadTimeout",
    "WriteTimeout", "PoolTimeout", "ReadError", "WriteError", "APIConnectionError",
    "ServerError", "ChunkedEncodingError", "IncompleteRead",
)


def _is_transient(error: Exception, markers) -> bool:
    if type(error).__name__ in _TRANSIENT_TYPES:
        return True
    message = str(error)
    return any(marker in message for marker in markers)

def _with_retry(fn, *, max_attempts: int = 6):
    """Call fn(), retrying on 429/RESOURCE_EXHAUSTED with the server's suggested
    delay (or exponential backoff). Raises after max_attempts. fn is responsible
    for its own throttling so the retry loop does not double-count it."""
    for attempt in range(max_attempts):
        try:
            return fn()
        except Exception as e:  # google.genai.errors.ClientError etc.
            msg = str(e)
            # 503 UNAVAILABLE is as common as 429 on a busy model and clears the
            # same way. Retrying only 429 meant a transient overload aborted a
            # collection run that had already spent real money.
            transient = _is_transient(
                e, ("429", "500", "502", "503", "504", "RESOURCE_EXHAUSTED", "UNAVAILABLE")
            )
            # A daily free-tier quota is the one 429 that will still be a 429
            # after a sleep, so it is raised immediately rather than retried.
            if "free_tier" in msg and "limit:" in msg:
                raise
            if not transient or attempt == max_attempts - 1:
                raise
            m = _RETRY_RE.search(msg)
            delay = float(m.group(1)) + 1.0 if m else min(2 ** attempt, 60)
            time.sleep(delay + random.uniform(0, 1.0))
    raise RuntimeError("unreachable")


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


def _record_call() -> None:
    """Add this request to the day's free-tier ledger.

    Recorded here, at the one place every Gemini request passes through, so the
    ledger counts what was actually sent: retries included, intentions excluded.
    A task's Budget reads this to know what is left tomorrow.
    """
    from . import budget

    budget.record(1)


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
    cfg = types.GenerateContentConfig(
        system_instruction=system_prompt,
        temperature=temperature,
        response_mime_type="application/json" if json_output else None,
    )

    holder: dict = {}

    def _call():
        # Throttle outside the timer so queue-wait is not counted as latency.
        _throttle()
        _record_call()
        t0 = time.perf_counter()
        resp = client.models.generate_content(model=model, contents=user_prompt, config=cfg)
        holder["total_s"] = time.perf_counter() - t0
        return resp

    response = _with_retry(_call)
    total_s = holder["total_s"]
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
    cfg = types.GenerateContentConfig(
        system_instruction=system_prompt, temperature=temperature,
    )
    pieces: list[str] = []
    ttft: float | None = None
    pt = ct = tt = 0
    holder: dict = {}

    def _call():
        nonlocal pieces, ttft, pt, ct, tt
        pieces, ttft, pt, ct, tt = [], None, 0, 0, 0
        _throttle()
        _record_call()
        start = time.perf_counter()
        stream = client.models.generate_content_stream(model=model, contents=user_prompt, config=cfg)
        for chunk in stream:
            if chunk.text:
                if ttft is None:
                    ttft = time.perf_counter() - start
                pieces.append(chunk.text)
            u = getattr(chunk, "usage_metadata", None)
            if u is not None:
                cpt, cct, ctt = _usage(chunk)
                pt, ct, tt = cpt or pt, cct or ct, ctt or tt
        holder["total_s"] = time.perf_counter() - start

    _with_retry(_call)
    total_s = holder["total_s"]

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
