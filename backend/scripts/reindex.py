"""Re-ingest documents that are already uploaded.

Ingestion happens once, at upload, so a document indexed before a pipeline
change keeps whatever chunks it had. Turning on figure descriptions therefore
does nothing for a corpus that is already in the index until it is rebuilt,
which is what this does: drop each document's chunks and run it through
ingestion again from the PDF still on disk. Nothing is re-uploaded and no
document id changes, so conversations that cite these documents keep working.

Run it from the backend directory, so the .env alongside it is loaded:

    cd backend
    .venv/Scripts/python.exe -m scripts.reindex                  # what it would do
    .venv/Scripts/python.exe -m scripts.reindex --yes            # do it
    .venv/Scripts/python.exe -m scripts.reindex --yes --filter Hadoop
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path

_BACKEND = Path(__file__).resolve().parents[1]
if str(_BACKEND) not in sys.path:
    sys.path.insert(0, str(_BACKEND))

from app.config import get_settings  # noqa: E402
from app.services import vision  # noqa: E402
from app.services.ingestion import ingest_document  # noqa: E402
from app.services.store import get_record_store, get_vector_store  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(message)s")
logger = logging.getLogger("reindex")

# Gemini 2.5 Flash list price, USD per million tokens, and the rough size of one
# description call: a 1080x810 render plus the prompt, against a short reply.
# An estimate, printed so the number is visible before anything is spent.
_USD_IN, _USD_OUT = 0.30, 2.50
_TOKENS_IN, _TOKENS_OUT = 1_350, 120
_USD_TO_GBP = 0.78


def qualifying_pages(path: Path) -> int:
    """How many pages of this document would be sent to the vision model."""
    import fitz

    try:
        with fitz.open(path) as doc:
            return sum(1 for page in doc if vision.worth_describing(page))
    except Exception:
        logger.exception("Could not inspect %s", path.name)
        return 0


def estimate_gbp(pages: int) -> float:
    usd = pages * (_TOKENS_IN / 1e6 * _USD_IN + _TOKENS_OUT / 1e6 * _USD_OUT)
    return usd * _USD_TO_GBP


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--yes", action="store_true", help="actually do it")
    parser.add_argument("--filter", default="", help="only documents whose filename contains this")
    args = parser.parse_args()

    settings = get_settings()
    records = get_record_store()
    vectors = get_vector_store()

    documents = [
        d for d in records.list_documents()
        if args.filter.lower() in d["filename"].lower()
    ]
    if not documents:
        sys.exit("No documents matched.")

    print(f"\nFigure descriptions: {'ON' if settings.enable_image_descriptions else 'OFF'}")
    if not settings.enable_image_descriptions:
        print("  Re-indexing with them off just rebuilds the same text-only chunks.")
        print("  Set ENABLE_IMAGE_DESCRIPTIONS=true in backend/.env first.\n")

    total_pages = 0
    print(f"\n{'pages to describe':>18}  document")
    for doc in documents:
        pages = qualifying_pages(Path(doc["path"])) if settings.enable_image_descriptions else 0
        total_pages += pages
        print(f"{pages:>18}  {doc['filename'][:64]}")

    print(f"\n{len(documents)} document(s), {total_pages} description call(s)")
    if total_pages:
        print(f"estimated cost: about GBP {estimate_gbp(total_pages):.2f} (list price, an estimate)")
        print(f"estimated time: about {total_pages * 2 / max(settings.vision_workers, 1) / 60:.0f} min")

    if not args.yes:
        print("\nDry run. Re-run with --yes to rebuild these documents.\n")
        return

    print()
    for i, doc in enumerate(documents, start=1):
        started = time.perf_counter()
        # Drop the old chunks first, or the document ends up in the index twice.
        vectors.remove_document(doc["id"])
        records.set_document_status(doc["id"], "indexing")
        ingest_document(doc["id"])

        current = records.get_document(doc["id"])
        status = current["status"] if current else "gone"
        elapsed = time.perf_counter() - started
        print(f"  [{i}/{len(documents)}] {status:8s} {elapsed:6.1f}s  {doc['filename'][:56]}")
        if status == "error" and current:
            print(f"            {current.get('error')}")

    with vectors.lock:
        print(f"\nIndex now holds {len(vectors.chunks)} chunks.\n")


if __name__ == "__main__":
    main()
