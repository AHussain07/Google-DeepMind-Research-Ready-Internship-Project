"""Confidence scoring for chat answers.

Primary signal: faithfulness. One verification call breaks the answer into
factual claims and checks each against the retrieved context; confidence is
the share of supported claims. This is the same construct as the RAGAS
faithfulness metric, so the live score and the evaluation metric share one
definition.

Secondary signal: retrieval strength, the mean cosine similarity of the
retrieved chunks, so low confidence can be attributed to weak retrieval
versus unsupported generation.
"""

import json
import logging

from .. import prompts
from ..config import get_settings
from . import llm

logger = logging.getLogger(__name__)


def retrieval_strength(chunks: list[dict]) -> float | None:
    """Mean cosine similarity of the retrieved chunks, clipped to [0, 1].
    None when nothing was retrieved."""
    if not chunks:
        return None
    scores = [min(max(chunk["score"], 0.0), 1.0) for chunk in chunks]
    return round(sum(scores) / len(scores), 3)


def _parse_verdict(raw: str) -> tuple[int, int] | None:
    """Extract (supported, total) claim counts from the verification reply.
    Tolerates stray text around the JSON object. None when unparseable."""
    start = raw.find("{")
    end = raw.rfind("}")
    if start == -1 or end <= start:
        return None
    try:
        data = json.loads(raw[start : end + 1])
    except ValueError:
        return None

    # Prefer recounting the per claim verdicts over trusting the totals.
    claims = data.get("claims")
    if isinstance(claims, list) and claims:
        supported = sum(
            1 for claim in claims if isinstance(claim, dict) and claim.get("supported") is True
        )
        return supported, len(claims)

    try:
        supported = int(data["supported_claims"])
        total = int(data["total_claims"])
    except (KeyError, TypeError, ValueError):
        return None
    if total < 0 or supported < 0:
        return None
    return min(supported, total), total


def faithfulness_score(answer: str, context: str) -> int | None:
    """Confidence as supported claims over total claims, 0 to 100. None when
    scoring is disabled, fails, or the answer contains no factual claims."""
    if not get_settings().enable_confidence:
        return None

    user_prompt = f"SOURCES:\n{context}\n\nANSWER:\n{answer}"
    try:
        raw = llm.generate(
            system_prompt=prompts.FAITHFULNESS_PROMPT,
            user_prompt=user_prompt,
            temperature=0.0,
            json_output=True,
        )
    except Exception:
        logger.exception("Faithfulness check failed, reporting no confidence")
        return None

    parsed = _parse_verdict(raw)
    if parsed is None:
        logger.warning("Unparseable faithfulness verdict: %.200s", raw)
        return None

    supported, total = parsed
    if total == 0:
        return None  # no factual claims to verify, confidence not applicable
    return round(100 * supported / total)
