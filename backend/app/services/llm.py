"""Thin wrapper around the Gemini API (current google-genai SDK).

All LLM calls go through generate() so the provider can be swapped later
without touching the rest of the code.
"""

import threading
from collections.abc import Iterator

from ..config import get_settings


class LLMNotConfiguredError(RuntimeError):
    pass


_client = None
_lock = threading.Lock()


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
    response = client.models.generate_content(
        model=settings.gemini_model,
        contents=user_prompt,
        config=types.GenerateContentConfig(
            system_instruction=system_prompt,
            temperature=temperature,
            response_mime_type="application/json" if json_output else None,
        ),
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
