"""Shared BGE-M3 embedder.

The model is loaded once and reused. Loading is kicked off in a background
thread at startup (see main.py) so the API starts serving immediately; any
caller that needs embeddings before loading finishes simply blocks until it
is ready. sentence_transformers is imported lazily because it pulls in torch,
which is slow to import and not needed for most endpoints.
"""

import threading
import time

import numpy as np

from ..config import get_settings

_model = None
_lock = threading.Lock()


def _load_model():
    global _model
    with _lock:
        if _model is None:
            from sentence_transformers import SentenceTransformer

            settings = get_settings()
            _model = SentenceTransformer(settings.embedding_model)
    return _model


def preload_in_background(delay_seconds: float = 3.0) -> None:
    """Warm the model without racing API startup: importing torch and
    loading the weights saturates the CPU for several seconds, which was
    measured to delay the first page load by around ten seconds. A short
    head start lets the documents panel and chat history load first."""

    def _target() -> None:
        time.sleep(delay_seconds)
        _load_model()

    thread = threading.Thread(target=_target, name="embedder-preload", daemon=True)
    thread.start()


def embed_texts(texts: list[str]) -> np.ndarray:
    """Embed texts into normalised float32 vectors (1024 dims for BGE-M3)."""
    model = _load_model()
    vectors = model.encode(
        texts,
        normalize_embeddings=True,
        batch_size=16,
        show_progress_bar=False,
    )
    return np.asarray(vectors, dtype="float32")
