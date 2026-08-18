"""Ingestion: extract text per page or slide, chunk with overlap, embed,
and add to the FAISS index. Runs as a FastAPI background task."""

"""PyMuPDF and python-pptx are imported inside the extract functions: they
only run during ingestion, and importing them at module load adds about a
second to API startup, which delays the first page load."""

import logging

from ..config import get_settings
from . import embeddings, vision
from .store import get_record_store, get_vector_store

logger = logging.getLogger(__name__)


def _combine(text: str, figure: str | None) -> str:
    """A page's extracted text plus its figure description, if it has one."""
    return "\n\n".join(part for part in (text, figure) if part).strip()


def extract_pdf(path: str) -> list[tuple[str, str]]:
    """Return (location, text) pairs, one per page with any content.

    A page qualifies on its extracted text or on its figure description. That
    second route matters: a slide holding nothing but a diagram used to extract
    to an empty string and be dropped from the index entirely.
    """
    import fitz  # PyMuPDF

    pages = []
    with fitz.open(path) as doc:
        figures = vision.describe_pdf_figures(doc)
        for number, page in enumerate(doc, start=1):
            text = _combine(page.get_text().strip(), figures.get(number))
            if text:
                pages.append((f"page {number}", text))
    return pages


def extract_pptx(path: str) -> list[tuple[str, str]]:
    """Return (location, text) pairs, one per slide with any content."""
    from pptx import Presentation

    slides = []
    presentation = Presentation(path)
    figures = vision.describe_pptx_figures(presentation)
    for number, slide in enumerate(presentation.slides, start=1):
        parts = []
        for shape in slide.shapes:
            if shape.has_text_frame:
                parts.append(shape.text_frame.text)
            elif shape.has_table:
                for row in shape.table.rows:
                    parts.append(" | ".join(cell.text for cell in row.cells))
        text = "\n".join(p.strip() for p in parts if p.strip())
        text = _combine(text, figures.get(number))
        if text:
            slides.append((f"slide {number}", text))
    return slides


def chunk_text(text: str, size: int, overlap: int) -> list[str]:
    """Split text into overlapping chunks. Sizes are in words, which is a
    close enough proxy for tokens at this scale. Chunks never cross a page
    or slide boundary so their location stays accurate."""
    words = text.split()
    if not words:
        return []
    step = max(size - overlap, 1)
    chunks = []
    for start in range(0, len(words), step):
        chunks.append(" ".join(words[start : start + size]))
        if start + size >= len(words):
            break
    return chunks


def ingest_document(doc_id: str) -> None:
    settings = get_settings()
    records = get_record_store()
    vectors = get_vector_store()

    doc = records.get_document(doc_id)
    if doc is None:
        return  # deleted before ingestion started

    try:
        if doc["type"] == "pdf":
            sections = extract_pdf(doc["path"])
        else:
            sections = extract_pptx(doc["path"])

        texts: list[str] = []
        metadatas: list[dict] = []
        for location, text in sections:
            for chunk in chunk_text(text, settings.chunk_size, settings.chunk_overlap):
                texts.append(chunk)
                metadatas.append(
                    {
                        "document_id": doc["id"],
                        "filename": doc["filename"],
                        "location": location,
                        "text": chunk,
                    }
                )

        if not texts:
            # With figure descriptions on, a picture-only document should still
            # have produced something, so reaching here means neither route
            # worked and the advice differs accordingly.
            detail = (
                "No readable content was found in this file, and its images could not be read either."
                if settings.enable_image_descriptions
                else "No readable text was found in this file. If it is a scanned document or a slide "
                "deck of images, turn on ENABLE_IMAGE_DESCRIPTIONS and upload it again."
            )
            records.set_document_status(doc_id, "error", detail)
            return

        embedded = embeddings.embed_texts(texts)

        # If the document was deleted while we were embedding, drop the work.
        if records.get_document(doc_id) is None:
            return

        vectors.add(embedded, metadatas)
        records.set_document_status(doc_id, "ready")
        logger.info("Indexed %s (%d chunks)", doc["filename"], len(texts))
    except Exception:
        logger.exception("Ingestion failed for %s", doc.get("filename", doc_id))
        records.set_document_status(
            doc_id,
            "error",
            "Something went wrong while processing this file. Please try uploading it again.",
        )
