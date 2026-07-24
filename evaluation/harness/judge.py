"""The LLM judge: Gemini 2.5 Pro.

Deliberately a different model from the generator (Gemini 2.5 Flash) so an
answer is not graded by the model that wrote it. It is the same *provider*,
though, so any judged metric carries a shared-bias caveat and is capped at
MODERATE defensibility in CV_METRICS.md. All judge calls run at temperature 0
and every raw verdict is saved to disk.
"""

from __future__ import annotations

import json
import re

from . import config as C
from . import instrumented

_JSON_OBJ = re.compile(r"\{.*\}", re.DOTALL)


class JudgeError(RuntimeError):
    pass


def ask(system_prompt: str, user_prompt: str, temperature: float = 0.0) -> instrumented.LLMResult:
    """One judge call, returning the full instrumented result (text + tokens +
    timing) so judging cost can be reported separately from generation cost."""
    return instrumented.generate(
        system_prompt=system_prompt,
        user_prompt=user_prompt,
        model=C.GEMINI_JUDGE_MODEL,
        temperature=temperature,
        json_output=True,
    )


def parse_json(text: str) -> dict:
    """Tolerant JSON extraction from a judge reply (strips fences / stray prose)."""
    text = text.strip()
    if text.startswith("```"):
        text = text.strip("`")
        text = text[text.find("{"):] if "{" in text else text
    m = _JSON_OBJ.search(text)
    if not m:
        raise JudgeError(f"No JSON object in judge reply: {text[:200]!r}")
    return json.loads(m.group(0))
