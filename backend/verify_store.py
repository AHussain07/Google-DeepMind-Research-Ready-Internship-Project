"""Verify the FAISS vector store logic with synthetic normalised vectors,
so no model download is needed. Covers add, cosine search, per-document
filtering, removal, and persistence across a reload."""

import os
import tempfile
from pathlib import Path

import numpy as np

tmp = Path(tempfile.mkdtemp())
os.environ["DATA_DIR"] = str(tmp)

from app.services.store import VectorStore

passed = failed = 0


def check(name, cond):
    global passed, failed
    if cond:
        passed += 1
        print(f"  ok   {name}")
    else:
        failed += 1
        print(f"  FAIL {name}")


def unit(vec):
    vec = np.asarray(vec, dtype="float32")
    return vec / np.linalg.norm(vec)


index_path = tmp / "faiss.index"
chunks_path = tmp / "chunks.json"
store = VectorStore(index_path, chunks_path)

# Three orthogonal-ish directions in 1024 space, two documents.
dim = 1024
a = np.zeros(dim, dtype="float32"); a[0] = 1.0
b = np.zeros(dim, dtype="float32"); b[1] = 1.0
c = np.zeros(dim, dtype="float32"); c[2] = 1.0

store.add(
    np.stack([unit(a), unit(b), unit(c)]),
    [
        {"document_id": "doc-a", "filename": "A.pdf", "location": "page 1", "text": "alpha"},
        {"document_id": "doc-a", "filename": "A.pdf", "location": "page 2", "text": "beta"},
        {"document_id": "doc-b", "filename": "B.pptx", "location": "slide 1", "text": "gamma"},
    ],
)

check("index holds 3 vectors", store.index.ntotal == 3)

# Query near vector a should return the alpha chunk first with score ~1.
res = store.search(unit(a * 0.9 + b * 0.1), top_k=2)
check("nearest chunk is alpha", res[0]["text"] == "alpha")
check("cosine score near 1", res[0]["score"] > 0.98)
check("returns top_k results", len(res) == 2)

# Filter to doc-b only: even a query near a must return only doc-b chunks.
res = store.search(unit(a), top_k=3, document_ids=["doc-b"])
check("filter restricts to doc-b", len(res) == 1 and res[0]["document_id"] == "doc-b")

# Remove doc-a and confirm its chunks are gone.
store.remove_document("doc-a")
check("index down to 1 vector", store.index.ntotal == 1)
res = store.search(unit(a), top_k=3)
check("only doc-b chunk remains", len(res) == 1 and res[0]["document_id"] == "doc-b")

# Reload from disk and confirm the survivor persisted.
reloaded = VectorStore(index_path, chunks_path)
check("index persisted across reload", reloaded.index.ntotal == 1)
res = reloaded.search(unit(c), top_k=1)
check("persisted chunk searchable", res and res[0]["text"] == "gamma")

print(f"\n{passed} passed, {failed} failed")
raise SystemExit(1 if failed else 0)
