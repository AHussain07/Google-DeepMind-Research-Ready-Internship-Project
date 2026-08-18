"""Thin wrapper around the Gemini API (current google-genai SDK).

All LLM calls go through generate() so the provider can be swapped later
without touching the rest of the code.
"""

import logging
import random
import re
import threading
import time
from collections.abc import Iterator

from ..config import get_settings


class LLMNotConfiguredError(RuntimeError):
    pass


_client = None
_lock = threading.Lock()

logger = logging.getLogger(__name__)

# Transient server-side conditions, as they appear in the SDK's error text.
# Gemini returns 503 UNAVAILABLE under load and 429 on a rate limit, and both
# clear on their own; anything else is a real error and is raised at once.
_RETRYABLE = ("429", "500", "502", "503", "504", "RESOURCE_EXHAUSTED", "UNAVAILABLE")
_MAX_ATTEMPTS = 4

# The server's own "try again in Ns" hint, which is far better than guessing.
_RETRY_DELAY = re.compile(r"retry in (\d+(?:\.\d+)?)s", re.I)
# A *daily* free-tier quota, as opposed to the per-minute rate limit. Both are
# 429s, but only one of them clears if you wait a few seconds.
_DAILY_QUOTA = re.compile(r"free_tier.*limit:\s*(\d+)", re.I | re.S)
# Never sleep longer than this inside one request; past it, fail and let the
# caller decide.
_MAX_DELAY_S = 30.0
# Transport failures carry no status code, so they are matched by exception type
# rather than message: a dropped connection is as transient as a 503.
_TRANSIENT_TYPES = (
    "RemoteProtocolError", "ConnectError", "ConnectTimeout", "ReadTimeout",
    "WriteTimeout", "PoolTimeout", "ReadError", "WriteError", "ServerError",
)


class QuotaExhaustedError(RuntimeError):
    """The day's free-tier allowance is gone. Waiting will not help."""


def _with_retry(call, what: str):
    """Run a request, retrying the failures that are worth retrying.

    Ingestion sends hundreds of these back to back, and a single 503 used to
    mean a slide was silently indexed without its diagram: the caller degrades
    gracefully, so nothing looked wrong. Retrying here is what makes that
    graceful degradation a last resort rather than the common case.

    A daily quota is treated separately, because retrying it is pure waste: it
    is the one 429 that will still be a 429 in thirty seconds, and a batch that
    keeps trying spends minutes discovering that for every remaining page.
    """
    for attempt in range(_MAX_ATTEMPTS):
        try:
            return call()
        except Exception as error:
            message = str(error)

            if _DAILY_QUOTA.search(message):
                limit = _DAILY_QUOTA.search(message).group(1)
                raise QuotaExhaustedError(
                    f"{what} stopped: this key's daily free-tier allowance of {limit} "
                    "requests is used up. It resets at midnight Pacific time. Enable "
                    "billing on the key to lift it."
                ) from error

            transient = (type(error).__name__ in _TRANSIENT_TYPES
                         or any(marker in message for marker in _RETRYABLE))
            if not transient or attempt == _MAX_ATTEMPTS - 1:
                raise

            # Honour the server's own hint where it gives one.
            hint = _RETRY_DELAY.search(message)
            delay = float(hint.group(1)) + 1 if hint else 2**attempt + random.uniform(0, 1)
            if delay > _MAX_DELAY_S:
                raise
            logger.info(
                "%s failed (%.60s); retrying in %.1fs [%d/%d]",
                what, message, delay, attempt + 1, _MAX_ATTEMPTS - 1,
            )
            time.sleep(delay)
    raise RuntimeError("unreachable")


def _get_client():
    global _client
    with _lock:
        if _client is None:
            settings = get_settings()
            if not settings.gemini_api_key:
                raise LLMNotConfiguredError(
                    "The Gemini API key is not configured. Set GEMINI_API_KEY in the backend .env file."
                )
            from google import genai

            _client = genai.Client(api_key=settings.gemini_api_key)
    return _client


def generate(
    system_prompt: str,
    user_prompt: str,
    temperature: float = 0.2,
    json_output: bool = False,
) -> str:
    from google.genai import types

    settings = get_settings()
    client = _get_client()
    response = _with_retry(
        lambda: client.models.generate_content(
            model=settings.gemini_model,
            contents=user_prompt,
            config=types.GenerateContentConfig(
                system_instruction=system_prompt,
                temperature=temperature,
                response_mime_type="application/json" if json_output else None,
            ),
        ),
        what="Generation",
    )
    return (response.text or "").strip()


def describe_image(
    image_bytes: bytes,
    mime_type: str,
    system_prompt: str,
    user_prompt: str,
    temperature: float = 0.0,
) -> str:
    """Read an image and return what it shows.

    Used by the ingestion pipeline to make slide figures searchable. Runs at
    temperature 0: this is transcription, and the same slide should not describe
    itself differently on a re-upload.
    """
    from google.genai import types

    settings = get_settings()
    client = _get_client()
    response = _with_retry(
        lambda: client.models.generate_content(
            model=settings.vision_model,
            contents=[
                types.Part.from_bytes(data=image_bytes, mime_type=mime_type),
                user_prompt,
            ],
            config=types.GenerateContentConfig(
                system_instruction=system_prompt,
                temperature=temperature,
            ),
        ),
        what="Image description",
    )
    return (response.text or "").strip()


def generate_stream(
    system_prompt: str,
    user_prompt: str,
    temperature: float = 0.2,
) -> Iterator[str]:
    """Yield the answer in pieces as the model produces it.

    Used by the streaming chat endpoint so the student sees the reply forming
    rather than waiting on the whole thing. Faithfulness scoring still needs the
    complete answer, so it runs after the stream finishes.
    """
    from google.genai import types

    settings = get_settings()
    client = _get_client()
    stream = client.models.generate_content_stream(
        model=settings.gemini_model,
        contents=user_prompt,
        config=types.GenerateContentConfig(
            system_instruction=system_prompt,
            temperature=temperature,
        ),
    )
    for chunk in stream:
        if chunk.text:
            yield chunk.text
