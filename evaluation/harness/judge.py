"""The LLM judge: Claude, a different provider from the Gemini tutor.

The system under test generates on Gemini 2.5 Flash. The judge runs on Claude,
which matters for two reasons:

1. **No self-preference bias.** A model rates its own output more favourably
   than a third party does. The previous judge was Gemini 2.5 Pro: a different
   model, but the same provider and the same training lineage, which is why
   every judged metric was capped at MODERATE defensibility in CV_METRICS.md.
   A different provider removes that caveat.
2. **Off the Gemini quota.** The tutor's key is on the free tier (5 req/min,
   ~20 Flash req/day), and that ceiling is what bounds the whole study. Judging
   on Anthropic means the day's Gemini budget is spent entirely on generating
   answers, and the judging pass runs afterwards in one go.

Every judge call uses structured output (`messages.parse`), so a verdict either
validates against its schema or raises. There is no free-text JSON to repair.

Setup:
    pip install -r evaluation/requirements-eval.txt
    # add ANTHROPIC_API_KEY=sk-ant-... to backend/.env (or export it)

Note for this machine: Avast intercepts TLS, so httpx (and therefore the
Anthropic SDK) needs Avast's CA in the bundle SSL_CERT_FILE points at.
config.ensure_ca_bundle() does that, and get_client() calls it.
"""

from __future__ import annotations

import os
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import TypeVar

import anthropic
from pydantic import BaseModel

from . import config as C

BACKEND_ENV = C.BACKEND_DIR / ".env"

T = TypeVar("T", bound=BaseModel)


class JudgeError(RuntimeError):
    """The judge could not produce a usable verdict."""


@dataclass
class JudgeResult:
    """One judge call: the verdict plus what it cost.

    Mirrors instrumented.LLMResult so judging cost can be reported alongside
    generation cost in the same tables.
    """

    text: str
    input_tokens: int
    output_tokens: int
    model: str
    parsed: BaseModel | None = None

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens

    def cost_usd(self) -> float:
        price = C.JUDGE_PRICING_USD_PER_MTOK.get(self.model)
        if price is None:
            return 0.0
        return (
            self.input_tokens / 1e6 * price["input"]
            + self.output_tokens / 1e6 * price["output"]
        )

    def cost_gbp(self) -> float:
        return self.cost_usd() * C.USD_TO_GBP


def load_backend_env(path: Path = BACKEND_ENV) -> None:
    """Load backend/.env into os.environ so ANTHROPIC_API_KEY can live there.

    The FastAPI app gets this for free from pydantic-settings; a standalone
    script does not, so it has to read the file itself. Variables already set
    in the real environment win, so an exported key still overrides the file.
    """
    if not path.is_file():
        return
    try:
        from dotenv import load_dotenv
    except ImportError:  # pragma: no cover - python-dotenv ships with pydantic-settings
        return
    load_dotenv(path, override=False)


_client: anthropic.Anthropic | None = None
_client_lock = threading.Lock()


def get_client() -> anthropic.Anthropic:
    """The shared judge client.

    One client per process so a batch of evaluations reuses the connection
    pool. A bare Anthropic() resolves ANTHROPIC_API_KEY, ANTHROPIC_AUTH_TOKEN,
    or an `ant auth login` profile, in that order; backend/.env is read first
    when no key is exported.
    """
    global _client
    with _client_lock:
        if _client is None:
            C.ensure_ca_bundle()
            if not os.environ.get("ANTHROPIC_API_KEY"):
                load_backend_env()
            # The SDK retries 429 and 5xx with backoff. A judging pass is long
            # and unattended, so it gets more patience than the default 2.
            _client = anthropic.Anthropic(max_retries=5)
    return _client


def has_key() -> bool:
    """True when a judge credential is available, without building a client."""
    if os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("ANTHROPIC_AUTH_TOKEN"):
        return True
    load_backend_env()
    return bool(os.environ.get("ANTHROPIC_API_KEY"))


def _call(
    system_prompt: str,
    user_prompt: str,
    output_format: type[T] | None,
    model: str,
    max_tokens: int,
    effort: str | None,
) -> JudgeResult:
    """One judge request, with the error handling every caller needs."""
    client = get_client()

    kwargs: dict = {
        "model": model,
        "max_tokens": max_tokens,
        # The system prompt is identical across a batch, so it is cached. The
        # rubrics here run past the 512 token minimum for this model; the
        # per-case content goes in the user turn, after the breakpoint.
        "system": [
            {
                "type": "text",
                "text": system_prompt,
                "cache_control": {"type": "ephemeral"},
            }
        ],
        "messages": [{"role": "user", "content": user_prompt}],
    }
    if effort:
        kwargs["output_config"] = {"effort": effort}
    if output_format is not None:
        kwargs["output_format"] = output_format

    try:
        method = client.messages.parse if output_format is not None else client.messages.create
        response = method(**kwargs)
    except anthropic.NotFoundError as exc:
        raise JudgeError(f"Unknown judge model {model!r}.") from exc
    except anthropic.AuthenticationError as exc:
        raise JudgeError("Anthropic rejected the credentials. Set ANTHROPIC_API_KEY.") from exc
    except anthropic.RateLimitError as exc:
        raise JudgeError("Rate limited by the Anthropic API; retry later.") from exc
    except anthropic.APIStatusError as exc:
        raise JudgeError(f"Anthropic API error {exc.status_code}: {exc.message}") from exc
    except anthropic.APIConnectionError as exc:
        raise JudgeError(
            "Could not reach the Anthropic API. On this machine that is usually "
            "TLS interception: point SSL_CERT_FILE at a bundle containing Avast's CA."
        ) from exc

    # Thinking is on by default on this model and its tokens count against
    # max_tokens, so a verdict can be cut off before it is written.
    if response.stop_reason == "max_tokens":
        raise JudgeError(
            f"The judge hit max_tokens ({max_tokens}) before finishing its verdict. "
            "Raise max_tokens, lower the effort, or shorten the context."
        )
    if response.stop_reason == "refusal":
        detail = getattr(response.stop_details, "category", None)
        raise JudgeError(f"The judge declined to grade this case (category: {detail}).")

    usage = response.usage
    text = "".join(block.text for block in response.content if block.type == "text")
    parsed = getattr(response, "parsed_output", None) if output_format is not None else None
    if output_format is not None and parsed is None:
        raise JudgeError("The judge returned output that did not match the schema.")

    return JudgeResult(
        text=text,
        input_tokens=usage.input_tokens,
        output_tokens=usage.output_tokens,
        model=model,
        parsed=parsed,
    )


def parse(
    system_prompt: str,
    user_prompt: str,
    output_format: type[T],
    model: str = C.JUDGE_MODEL,
    max_tokens: int = C.JUDGE_MAX_TOKENS,
    effort: str | None = C.JUDGE_EFFORT,
) -> tuple[T, JudgeResult]:
    """Grade one case against a schema. Returns (verdict, call record).

    Declare reasoning fields before their score fields in the schema.
    Constrained decoding follows schema order, so the model writes its
    justification first and then commits to a number, rather than picking a
    number and rationalising it afterwards.
    """
    result = _call(system_prompt, user_prompt, output_format, model, max_tokens, effort)
    return result.parsed, result  # type: ignore[return-value]


def ask(
    system_prompt: str,
    user_prompt: str,
    model: str = C.JUDGE_MODEL,
    max_tokens: int = C.JUDGE_MAX_TOKENS,
    effort: str | None = C.JUDGE_EFFORT,
) -> JudgeResult:
    """A free text judge call, for anything that is not a graded verdict."""
    return _call(system_prompt, user_prompt, None, model, max_tokens, effort)
