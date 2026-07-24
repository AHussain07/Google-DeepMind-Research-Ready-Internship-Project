"""Bring the real backend pipeline into the evaluation process.

The suite reuses the application's own ingestion, retrieval and generation code
so that what is measured is the system, not a re-implementation of it. To avoid
touching the developer's live index, each evaluation process points DATA_DIR at
its own dedicated directory (evaluation/index/<slug>/) *before* importing
app.config, exactly as backend/eval/run.py does.

A dedicated index is built once from the 28 uploaded PDFs via the app's own
ingestion path, then reused. Rebuilding with different chunk/embedding settings
(Task 9) just means a different slug and a different directory.

Because app.config caches settings and the stores are module singletons, one
OS process handles exactly one index configuration. Ablations that need a
different configuration are run as separate subprocesses.
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

# backend/ must be importable so `import app...` resolves.
_BACKEND = Path(__file__).resolve().parents[2] / "backend"
if str(_BACKEND) not in sys.path:
    sys.path.insert(0, str(_BACKEND))

from . import config as C  # noqa: E402


def _ensure_ca_bundle() -> None:
    """This machine runs Avast, which SSL-intercepts HTTPS. Python's certifi
    bundle does not trust Avast's MITM root, so Gemini calls fail with
    CERTIFICATE_VERIFY_FAILED. Point the SSL stack at Avast's CA (which httpx
    loads on top of certifi) when it is present and nothing is set yet. Harmless
    on machines without Avast."""
    if os.environ.get("SSL_CERT_FILE"):
        return
    candidates = [os.environ.get("NODE_EXTRA_CA_CERTS"),
                  r"C:\ProgramData\Avast Software\Avast\wscert.pem"]
    for c in candidates:
        if c and Path(c).exists():
            os.environ["SSL_CERT_FILE"] = c
            os.environ.setdefault("REQUESTS_CA_BUNDLE", c)
            return


def load_backend_env() -> bool:
    """Make the Gemini key available whatever the cwd. The app loads
    backend/.env only when run from backend/; the suite may run from the repo
    root, so the key is copied into the process environment here. Returns True
    when a key is present."""
    _ensure_ca_bundle()
    if os.environ.get("GEMINI_API_KEY"):
        return True
    env_path = _BACKEND / ".env"
    if env_path.exists():
        for line in env_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, _, value = line.partition("=")
            os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))
    return bool(os.environ.get("GEMINI_API_KEY"))


def configure_index(
    slug: str,
    chunk_size: int,
    chunk_overlap: int,
    embedding_model: str,
    top_k: int,
    min_similarity: float,
) -> Path:
    """Set the environment the app reads at import time. Must be called before
    any `import app...`. Returns the index directory path."""
    index_dir = C.INDEX_ROOT / slug
    index_dir.mkdir(parents=True, exist_ok=True)
    (index_dir / "uploads").mkdir(exist_ok=True)

    os.environ["DATA_DIR"] = str(index_dir)
    os.environ["CHUNK_SIZE"] = str(chunk_size)
    os.environ["CHUNK_OVERLAP"] = str(chunk_overlap)
    os.environ["EMBEDDING_MODEL"] = embedding_model
    os.environ["TOP_K"] = str(top_k)
    os.environ["MIN_SIMILARITY"] = str(min_similarity)
    # Do not race a background embedder against the ingest we are about to run.
    os.environ["EAGER_LOAD_EMBEDDINGS"] = "false"
    # The embedding model is already cached locally (production uses it). Force
    # offline so sentence-transformers/HF hub uses the cache instead of trying
    # to reach the network and failing. Only set for the shipped default model;
    # an alternate ablation model may legitimately need to download once.
    if embedding_model == C.EMBEDDING_MODEL:
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    return index_dir


def build_index_if_needed(index_dir: Path) -> dict:
    """Ingest all 28 uploads into the configured index using the app's own
    ingestion code. Idempotent: skips when the index already has content.

    Returns build stats (chunks, wall-clock seconds, on-disk bytes). When the
    index is reused, seconds is reported as 0.0 and 'built' is False.
    """
    # Imported here, after configure_index has set the environment.
    from app.services import ingestion  # noqa: E402
    from app.services.store import get_record_store, get_vector_store  # noqa: E402

    vectors = get_vector_store()
    records = get_record_store()

    if not vectors.is_empty:
        return {
            "built": False,
            "chunks": vectors.index.ntotal,
            "seconds": 0.0,
            "index_bytes": _index_bytes(index_dir),
        }

    src_records = json.loads(C.RECORDS_PATH.read_text(encoding="utf-8"))["documents"]
    # Deterministic order: by filename, so the index build is reproducible.
    docs = sorted(src_records.values(), key=lambda d: d["filename"])

    start = time.perf_counter()
    for doc in docs:
        src_pdf = C.UPLOADS_DIR / f"{doc['id']}.pdf"
        if not src_pdf.exists():
            continue
        created = records.create_document(
            filename=doc["filename"],
            doc_type=doc["type"],
            path=str(src_pdf),
            doc_id=doc["id"],
        )
        ingestion.ingest_document(created["id"])
    seconds = time.perf_counter() - start

    return {
        "built": True,
        "chunks": vectors.index.ntotal,
        "seconds": round(seconds, 3),
        "index_bytes": _index_bytes(index_dir),
    }


def _index_bytes(index_dir: Path) -> int:
    total = 0
    for name in ("faiss.index", "chunks.json"):
        p = index_dir / name
        if p.exists():
            total += p.stat().st_size
    return total


def all_chunks() -> dict[int, dict]:
    """The live chunk metadata map {faiss_id: {document_id, filename, location,
    text}} for the configured index."""
    from app.services.store import get_vector_store

    return dict(get_vector_store().chunks)
