"""Retrieval: embed the question and search the FAISS index."""

from ..config import get_settings
from . import embeddings
from .store import get_vector_store


def retrieve(question: str, document_ids: list[str] | None = None) -> list[dict]:
    """Return the top chunks for the question, each with document_id,
    filename, location, text and score. Empty list when nothing is indexed."""
    settings = get_settings()
    vectors = get_vector_store()

    # Avoid loading the embedding model when there is nothing to search.
    if vectors.is_empty:
        return []

    query = embeddings.embed_texts([question])[0]
    return vectors.search(query, settings.top_k, document_ids)
