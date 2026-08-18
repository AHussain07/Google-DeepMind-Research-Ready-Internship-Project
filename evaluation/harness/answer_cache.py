"""Durable cache of tutor answers, keyed by everything that could change one.

A tutor answer costs a Gemini call, and the free tier allows about 20 a day, so
the three-mode study collects its answers over several days. Every answer is
written here the moment it is generated; every later pass, including all the
judging, reads from here. A run that stops on an exhausted budget loses nothing.

The cache key covers the question, the mode, the pipeline configuration and the
**hash of the system prompt that produced it**. That last part matters: editing
a mode prompt in backend/app/prompts.py silently changes the system under test,
and without the prompt in the key the study would keep grading answers written
by a tutor that no longer exists.

Cached entries are plain JSON, one file per answer, so a half-finished
collection can be inspected, diffed and committed like any other artefact.
"""

from __future__ import annotations

import hashlib
import json
import threading
from dataclasses import asdict, is_dataclass
from datetime import UTC, datetime
from pathlib import Path

from . import config as C

_lock = threading.Lock()


def prompt_fingerprint(system_prompt: str) -> str:
    """Short hash of the system prompt the answer was generated under."""
    return hashlib.sha256(system_prompt.encode("utf-8")).hexdigest()[:12]


def key(
    question: str,
    approach: str,
    prompt_hash: str,
    slug: str = "",
    history: list | None = None,
) -> str:
    """The cache key: a hash of everything that determines the answer.

    `history` is included so a multi-turn dialogue caches per turn: turn three
    of a conversation is a different answer from turn one of the same question.
    """
    parts = [
        question.strip(),
        approach,
        prompt_hash,
        slug or C.DEFAULT.slug(),
        json.dumps(history or [], sort_keys=True, ensure_ascii=False),
    ]
    digest = hashlib.sha256("\x00".join(parts).encode("utf-8")).hexdigest()[:16]
    return f"{approach}_{digest}"


def _path(cache_key: str, directory: Path | None = None) -> Path:
    return (directory or C.ANSWER_CACHE_DIR) / f"{cache_key}.json"


def load(cache_key: str, directory: Path | None = None) -> dict | None:
    """The cached record, or None when this answer has not been generated."""
    path = _path(cache_key, directory)
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except ValueError:
        return None  # truncated by an interrupted write: regenerate it


def save(cache_key: str, record, directory: Path | None = None) -> Path:
    """Write one answer to the cache. Accepts a dataclass or a plain dict."""
    payload = asdict(record) if is_dataclass(record) and not isinstance(record, type) else dict(record)
    payload.setdefault("cached_utc", datetime.now(UTC).isoformat())
    payload.setdefault("cache_key", cache_key)

    path = _path(cache_key, directory)
    with _lock:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
        tmp.replace(path)
    return path


def stats(directory: Path | None = None) -> dict:
    """How much of the study has been collected, for the progress line."""
    root = directory or C.ANSWER_CACHE_DIR
    if not root.exists():
        return {"total": 0, "by_mode": {}}
    by_mode: dict[str, int] = {}
    total = 0
    for path in root.glob("*.json"):
        total += 1
        mode = path.stem.split("_", 1)[0]
        by_mode[mode] = by_mode.get(mode, 0) + 1
    return {"total": total, "by_mode": by_mode}
