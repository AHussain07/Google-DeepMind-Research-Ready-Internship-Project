import logging
import time
from contextlib import suppress
from pathlib import Path

from fastapi import APIRouter, BackgroundTasks, File, HTTPException, UploadFile

from ..config import get_settings
from ..schemas import DocumentOut
from ..services import ingestion
from ..services.store import get_record_store, get_vector_store, new_id

router = APIRouter(tags=["documents"])
logger = logging.getLogger(__name__)

ALLOWED_EXTENSIONS = {".pdf": "pdf", ".pptx": "pptx"}


@router.get("/documents", response_model=list[DocumentOut])
def list_documents() -> list[DocumentOut]:
    start = time.perf_counter()
    docs = get_record_store().list_documents()
    if get_settings().debug_timing:
        logger.info("timing: list_documents data access %.1f ms (%d docs)", (time.perf_counter() - start) * 1000, len(docs))
    return [DocumentOut(**doc) for doc in docs]


@router.post("/documents", response_model=DocumentOut, status_code=201)
async def upload_document(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
) -> DocumentOut:
    filename = file.filename or "upload"
    extension = Path(filename).suffix.lower()
    if extension not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail="Only PDF and PPTX files are supported. Please upload a .pdf or .pptx file.",
        )

    content = await file.read()
    if not content:
        raise HTTPException(status_code=400, detail="The uploaded file is empty.")

    settings = get_settings()
    records = get_record_store()

    doc_id = new_id()
    destination = settings.upload_dir / f"{doc_id}{extension}"
    destination.write_bytes(content)

    # The record starts as "indexing" and ingestion runs in the background,
    # so this request returns straight away and the frontend can poll.
    doc = records.create_document(
        filename=filename,
        doc_type=ALLOWED_EXTENSIONS[extension],
        path=str(destination),
        doc_id=doc_id,
    )
    background_tasks.add_task(ingestion.ingest_document, doc_id)
    return DocumentOut(**doc)


@router.get("/documents/{document_id}", response_model=DocumentOut)
def get_document(document_id: str) -> DocumentOut:
    doc = get_record_store().get_document(document_id)
    if doc is None:
        raise HTTPException(status_code=404, detail="Document not found.")
    return DocumentOut(**doc)


@router.delete("/documents/{document_id}", status_code=204)
def delete_document(document_id: str) -> None:
    records = get_record_store()
    doc = records.delete_document(document_id)
    if doc is None:
        raise HTTPException(status_code=404, detail="Document not found.")

    get_vector_store().remove_document(document_id)

    if doc.get("path"):
        # The index and record are already gone, so a stray file is harmless.
        with suppress(OSError):
            Path(doc["path"]).unlink(missing_ok=True)
