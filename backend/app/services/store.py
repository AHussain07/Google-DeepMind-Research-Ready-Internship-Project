"""Persistence: FAISS vector store plus a small JSON record store.

The FAISS index holds normalised BGE-M3 vectors in an IndexFlatIP wrapped in
an IndexIDMap2, so inner product equals cosine similarity and chunks can be
removed by id when a document is deleted. Chunk metadata lives in a parallel
JSON file keyed by FAISS id. Documents and conversations live in a second
JSON file. Everything survives a restart.
"""

import json
import os
import threading
import uuid
from datetime import UTC, datetime
from pathlib import Path

import faiss
import numpy as np

from ..config import get_settings

EMBEDDING_DIM = 1024  # BGE-M3 dense vector size


def now_iso() -> str:
    return datetime.now(UTC).isoformat()


def new_id() -> str:
    return uuid.uuid4().hex[:12]


def _atomic_write_json(path: Path, data) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, path)


class VectorStore:
    def __init__(self, index_path: Path, chunks_path: Path):
        self.index_path = index_path
        self.chunks_path = chunks_path
        self.lock = threading.RLock()

        if index_path.exists():
            self.index = faiss.read_index(str(index_path))
        else:
            self.index = faiss.IndexIDMap2(faiss.IndexFlatIP(EMBEDDING_DIM))

        # chunk id (int) -> {document_id, filename, location, text}
        self.chunks: dict[int, dict] = {}
        self.next_id = 0
        if chunks_path.exists():
            raw = json.loads(chunks_path.read_text(encoding="utf-8"))
            self.chunks = {int(k): v for k, v in raw.get("chunks", {}).items()}
            self.next_id = raw.get("next_id", 0)

    def _save(self) -> None:
        faiss.write_index(self.index, str(self.index_path))
        _atomic_write_json(
            self.chunks_path,
            {"next_id": self.next_id, "chunks": {str(k): v for k, v in self.chunks.items()}},
        )

    def add(self, embeddings: np.ndarray, metadatas: list[dict]) -> None:
        with self.lock:
            ids = np.arange(self.next_id, self.next_id + len(metadatas), dtype="int64")
            self.index.add_with_ids(embeddings, ids)
            for chunk_id, meta in zip(ids.tolist(), metadatas, strict=True):
                self.chunks[chunk_id] = meta
            self.next_id += len(metadatas)
            self._save()

    def search(
        self,
        query: np.ndarray,
        top_k: int,
        document_ids: list[str] | None = None,
    ) -> list[dict]:
        """Return the top_k chunk metadatas with scores, optionally
        restricted to the given document ids."""
        with self.lock:
            if self.index.ntotal == 0:
                return []

            # When filtering, fetch a wider net first, then filter down.
            fetch = top_k if not document_ids else min(max(top_k * 5, 50), self.index.ntotal)
            fetch = min(fetch, self.index.ntotal)

            scores, ids = self.index.search(query.reshape(1, -1), fetch)
            allowed = set(document_ids) if document_ids else None

            results = []
            for score, chunk_id in zip(scores[0].tolist(), ids[0].tolist(), strict=True):
                if chunk_id == -1:
                    continue
                meta = self.chunks.get(chunk_id)
                if meta is None:
                    continue
                if allowed is not None and meta["document_id"] not in allowed:
                    continue
                results.append({**meta, "score": score})
                if len(results) >= top_k:
                    break
            return results

    def remove_document(self, document_id: str) -> None:
        with self.lock:
            ids = [cid for cid, meta in self.chunks.items() if meta["document_id"] == document_id]
            if not ids:
                return
            self.index.remove_ids(np.asarray(ids, dtype="int64"))
            for cid in ids:
                del self.chunks[cid]
            self._save()

    @property
    def is_empty(self) -> bool:
        with self.lock:
            return self.index.ntotal == 0


class RecordStore:
    """Documents and conversations, persisted to one JSON file."""

    def __init__(self, path: Path):
        self.path = path
        self.lock = threading.RLock()
        if path.exists():
            self.data = json.loads(path.read_text(encoding="utf-8"))
        else:
            self.data = {"documents": {}, "conversations": {}}

    def _save(self) -> None:
        _atomic_write_json(self.path, self.data)

    # -- documents ----------------------------------------------------------

    def create_document(self, filename: str, doc_type: str, path: str, doc_id: str | None = None) -> dict:
        with self.lock:
            doc = {
                "id": doc_id or new_id(),
                "filename": filename,
                "type": doc_type,
                "status": "indexing",
                "error": None,
                "path": path,
                "created_at": now_iso(),
            }
            self.data["documents"][doc["id"]] = doc
            self._save()
            return dict(doc)

    def list_documents(self) -> list[dict]:
        with self.lock:
            docs = sorted(self.data["documents"].values(), key=lambda d: d["created_at"])
            return [dict(d) for d in docs]

    def get_document(self, doc_id: str) -> dict | None:
        with self.lock:
            doc = self.data["documents"].get(doc_id)
            return dict(doc) if doc else None

    def set_document_status(self, doc_id: str, status: str, error: str | None = None) -> None:
        with self.lock:
            doc = self.data["documents"].get(doc_id)
            if doc is None:
                return  # deleted while indexing, nothing to update
            doc["status"] = status
            doc["error"] = error
            self._save()

    def delete_document(self, doc_id: str) -> dict | None:
        with self.lock:
            doc = self.data["documents"].pop(doc_id, None)
            if doc:
                self._save()
            return doc

    # -- conversations ------------------------------------------------------

    def create_conversation(self, title: str = "New chat") -> dict:
        with self.lock:
            conv = {
                "id": new_id(),
                "title": title,
                "updated_at": now_iso(),
                "messages": [],
            }
            self.data["conversations"][conv["id"]] = conv
            self._save()
            return dict(conv)

    def list_conversations(self) -> list[dict]:
        with self.lock:
            convs = sorted(
                self.data["conversations"].values(),
                key=lambda c: c["updated_at"],
                reverse=True,
            )
            return [{"id": c["id"], "title": c["title"], "updated_at": c["updated_at"]} for c in convs]

    def get_conversation(self, conv_id: str) -> dict | None:
        with self.lock:
            conv = self.data["conversations"].get(conv_id)
            return json.loads(json.dumps(conv)) if conv else None

    def delete_conversation(self, conv_id: str) -> dict | None:
        with self.lock:
            conv = self.data["conversations"].pop(conv_id, None)
            if conv:
                self._save()
            return conv

    def append_message(self, conv_id: str, message: dict) -> None:
        with self.lock:
            conv = self.data["conversations"].get(conv_id)
            if conv is None:
                return
            conv["messages"].append(message)
            conv["updated_at"] = now_iso()
            # Name an untitled conversation after its first question.
            if conv["title"] == "New chat" and message["role"] == "user":
                text = " ".join(message["text"].split())
                conv["title"] = text[:40] + ("…" if len(text) > 40 else "")
            self._save()


# -- module singletons -------------------------------------------------------

_vector_store: VectorStore | None = None
_record_store: RecordStore | None = None
_init_lock = threading.Lock()


def get_vector_store() -> VectorStore:
    global _vector_store
    with _init_lock:
        if _vector_store is None:
            settings = get_settings()
            _vector_store = VectorStore(settings.index_path, settings.chunks_path)
    return _vector_store


def get_record_store() -> RecordStore:
    global _record_store
    with _init_lock:
        if _record_store is None:
            settings = get_settings()
            _record_store = RecordStore(settings.records_path)
    return _record_store
