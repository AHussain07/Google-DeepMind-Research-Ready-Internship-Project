"""Study material generation: Summary, Flashcards, FAQ and Study Guide.

The material is built from the selected documents' indexed chunks, generated
as Markdown by Gemini under the same no-outside-knowledge rule as the tutor,
and kept in memory so it can be downloaded as Markdown or, best effort, PDF.
"""

import logging
import random
import re
import tempfile
import threading
from collections import OrderedDict
from datetime import UTC, datetime
from pathlib import Path

from .. import prompts
from . import llm
from .store import get_record_store, get_vector_store, new_id

logger = logging.getLogger(__name__)

# The PDF converters are imported once, on first use, behind a lock. They
# are optional (WeasyPrint needs GTK on Windows) and importing fpdf2 costs
# about a second, which would slow API startup for a rarely used feature.
_pdf_backends: dict | None = None
_pdf_import_lock = threading.Lock()

# genanki builds the .apkg (Anki deck) export for flashcards. It is optional in
# the same spirit as the PDF backends: if it is not installed the Markdown and
# PDF downloads still work and the frontend simply hides the Anki button.
_genanki = None
_genanki_loaded = False
_genanki_import_lock = threading.Lock()


def _load_genanki():
    global _genanki, _genanki_loaded
    with _genanki_import_lock:
        if not _genanki_loaded:
            try:
                import genanki

                _genanki = genanki
            except Exception:
                _genanki = None
            _genanki_loaded = True
    return _genanki


def _load_pdf_backends() -> dict:
    global _pdf_backends
    with _pdf_import_lock:
        if _pdf_backends is None:
            backends = {}
            try:
                import markdown as markdown_lib
                import weasyprint

                backends["weasyprint"] = (weasyprint, markdown_lib)
            except Exception:
                pass
            try:
                from fpdf import FPDF
                from fpdf.enums import XPos, YPos

                backends["fpdf"] = (FPDF, XPos, YPos)
            except Exception:
                pass
            _pdf_backends = backends
    return _pdf_backends

MATERIAL_TITLES = {
    "summary": "Summary",
    "flashcards": "Flashcards",
    "faq": "FAQ",
    "study_guide": "Study guide",
}

# Keep the prompt within a sensible size; word count is a fair token proxy.
MAX_MATERIAL_WORDS = 40_000

# Generated materials are held in memory only so they can be downloaded moments
# later. Without a bound every generation would be retained for the life of the
# process, so the oldest is evicted once the cap is reached. A download link
# therefore does not survive a restart, which is why the frontend offers the
# download immediately rather than storing the link.
MAX_RETAINED_GENERATIONS = 50

_generations: OrderedDict[str, dict] = OrderedDict()
_lock = threading.Lock()


class MaterialError(ValueError):
    """A user facing problem with a generation request (bad documents)."""


def _collect_material(document_ids: list[str]) -> str:
    """Assemble the selected documents' chunk text, grouped per document and
    ordered as indexed. Raises MaterialError when a document is unusable."""
    records = get_record_store()
    vectors = get_vector_store()

    sections = []
    total_words = 0
    for doc_id in dict.fromkeys(document_ids):  # dedupe, keep order
        doc = records.get_document(doc_id)
        if doc is None:
            raise MaterialError("One of the selected documents no longer exists. Refresh and try again.")
        if doc["status"] != "ready":
            raise MaterialError(f"'{doc['filename']}' is not ready yet. Wait for indexing to finish.")

        with vectors.lock:
            chunks = sorted(
                (
                    (chunk_id, meta)
                    for chunk_id, meta in vectors.chunks.items()
                    if meta["document_id"] == doc_id
                ),
                key=lambda item: item[0],
            )
        if not chunks:
            raise MaterialError(f"'{doc['filename']}' has no indexed content to generate from.")

        parts = [f"## {doc['filename']}"]
        for _, meta in chunks:
            words = meta["text"].split()
            if total_words + len(words) > MAX_MATERIAL_WORDS:
                parts.append("(remaining material omitted to stay within the size limit)")
                sections.append("\n\n".join(parts))
                logger.info("Material truncated at %d words", total_words)
                return "\n\n".join(sections)
            total_words += len(words)
            parts.append(f"({meta['location']}):\n{meta['text']}")
        sections.append("\n\n".join(parts))

    return "\n\n".join(sections)


def generate_material(material_type: str, document_ids: list[str]) -> dict:
    """Generate the requested material and register it for download.
    Returns {generation_id, material_type, content, filename, pdf_available}."""
    material = _collect_material(document_ids)

    content = llm.generate(
        system_prompt=prompts.material_prompt_for(material_type),
        user_prompt=f"MATERIAL:\n\n{material}",
        temperature=0.3,
    )
    if not content:
        raise MaterialError("Generation returned no content. Please try again.")

    generation_id = new_id()
    date = datetime.now(UTC).strftime("%Y-%m-%d")
    filename = f"{material_type.replace('_', '-')}-{date}"
    record = {
        "generation_id": generation_id,
        "material_type": material_type,
        "content": content,
        "filename": filename,
        "pdf_available": pdf_available(),
        # Anki export only makes sense for flashcards.
        "apkg_available": material_type == "flashcards" and apkg_available(),
    }
    with _lock:
        _generations[generation_id] = record
        while len(_generations) > MAX_RETAINED_GENERATIONS:
            evicted, _ = _generations.popitem(last=False)  # oldest first
            logger.info("Evicted generation %s to stay within the retention cap", evicted)
    return dict(record)


def get_generation(generation_id: str) -> dict | None:
    with _lock:
        record = _generations.get(generation_id)
        if record is None:
            return None
        _generations.move_to_end(generation_id)  # recently downloaded, keep it
        return dict(record)


# --- PDF export, best effort -------------------------------------------------
# WeasyPrint gives the nicest output but needs system libraries (GTK on
# Windows), so it is optional. fpdf2 is a pure Python fallback. Markdown
# download always works even when neither is available.


def pdf_available() -> bool:
    return bool(_load_pdf_backends())


def to_pdf(markdown_text: str, title: str) -> bytes | None:
    """Convert Markdown to PDF bytes, or None when no converter works."""
    backends = _load_pdf_backends()
    if "weasyprint" in backends:
        try:
            return _pdf_via_weasyprint(markdown_text, title, *backends["weasyprint"])
        except Exception:
            logger.exception("WeasyPrint failed, trying fpdf2")
    if "fpdf" in backends:
        try:
            return _pdf_via_fpdf(markdown_text, title, *backends["fpdf"])
        except Exception:
            logger.exception("PDF export failed")
    return None


def _pdf_via_weasyprint(markdown_text: str, title: str, weasyprint, markdown_lib) -> bytes:
    body = markdown_lib.markdown(markdown_text, extensions=["tables"])
    html = f"""<html><head><meta charset="utf-8"><title>{title}</title><style>
        body {{ font-family: sans-serif; font-size: 11pt; line-height: 1.5; margin: 2cm; }}
        h1, h2, h3 {{ line-height: 1.2; }}
        table {{ border-collapse: collapse; }}
        td, th {{ border: 1px solid #999; padding: 4px 8px; }}
    </style></head><body>{body}</body></html>"""
    return weasyprint.HTML(string=html).write_pdf()


_BOLD = re.compile(r"\*\*(.+?)\*\*")
_ITALIC = re.compile(r"(?<!\*)\*([^*]+)\*(?!\*)")
_CODE = re.compile(r"`([^`]*)`")


def _plain(line: str) -> str:
    """Strip inline Markdown markers; fpdf2 core fonts are latin-1 only, so
    replace characters outside that range rather than failing."""
    line = _BOLD.sub(r"\1", line)
    line = _ITALIC.sub(r"\1", line)
    line = _CODE.sub(r"\1", line)
    return line.encode("latin-1", "replace").decode("latin-1")


def _pdf_via_fpdf(markdown_text: str, title: str, FPDF, XPos, YPos) -> bytes:
    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=18)
    pdf.add_page()
    pdf.set_font("Helvetica", "B", 18)
    # new_x=LMARGIN is essential: multi_cell defaults to new_x=RIGHT, which
    # leaves the cursor at the right margin so the next full width cell has
    # no room and fpdf spins forever looking for space. wrapmode="CHAR"
    # lets long unbreakable tokens (URLs, email addresses) wrap mid word.
    cell_args = {"new_x": XPos.LMARGIN, "new_y": YPos.NEXT, "wrapmode": "CHAR"}
    pdf.multi_cell(0, 9, _plain(title), **cell_args)
    pdf.ln(2)

    for raw_line in markdown_text.splitlines():
        line = raw_line.rstrip()
        if not line.strip():
            pdf.ln(3)
            continue
        stripped = line.lstrip()
        if stripped.startswith("### "):
            pdf.set_font("Helvetica", "B", 12)
            text = stripped[4:]
        elif stripped.startswith("## "):
            pdf.set_font("Helvetica", "B", 14)
            text = stripped[3:]
        elif stripped.startswith("# "):
            pdf.set_font("Helvetica", "B", 16)
            text = stripped[2:]
        elif stripped.startswith(("- ", "* ")):
            pdf.set_font("Helvetica", "", 11)
            text = "- " + stripped[2:]
        else:
            pdf.set_font("Helvetica", "", 11)
            text = line
        pdf.multi_cell(0, 6, _plain(text), **cell_args)
    return bytes(pdf.output())


# --- Anki export (.apkg), best effort ----------------------------------------
# Flashcards are generated as "**Qn:** ... / **An:** ..." pairs. genanki turns
# those pairs into an Anki deck the student can import. Like the PDF backends it
# is optional; when genanki is missing the frontend hides the Anki button.

# A fixed model id keeps re-imports updating the same note type rather than
# piling up duplicates in the student's Anki collection. genanki requires ids
# in the 32 bit range.
_ANKI_MODEL_ID = 1607392319

# Captures each "**Qn:** question / **An:** answer" pair. The question runs to
# the answer marker and the answer to the next question marker or end of text,
# so multi line answers survive.
_FLASHCARD_RE = re.compile(
    r"\*\*Q\d+:\*\*\s*(?P<q>.+?)\s*\n+\s*\*\*A\d+:\*\*\s*(?P<a>.+?)"
    r"(?=\n\s*\*\*Q\d+:\*\*|\Z)",
    re.DOTALL,
)


def apkg_available() -> bool:
    return _load_genanki() is not None


def parse_flashcards(markdown_text: str) -> list[tuple[str, str]]:
    """Extract (question, answer) pairs from the flashcards Markdown."""
    return [
        (match.group("q").strip(), match.group("a").strip())
        for match in _FLASHCARD_RE.finditer(markdown_text)
    ]


def _field_html(text: str) -> str:
    """Render a card field's Markdown to the HTML Anki stores in a field."""
    backends = _load_pdf_backends()
    if "weasyprint" in backends:
        _, markdown_lib = backends["weasyprint"]
        return markdown_lib.markdown(text)
    # No Markdown renderer available: keep the text, just honour line breaks.
    escaped = text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    return escaped.replace("\n", "<br>")


def to_apkg(markdown_text: str, title: str) -> bytes | None:
    """Build an Anki deck (.apkg) from the flashcards Markdown, or None when
    genanki is unavailable or no cards could be parsed."""
    genanki = _load_genanki()
    if genanki is None:
        return None

    cards = parse_flashcards(markdown_text)
    if not cards:
        return None

    model = genanki.Model(
        _ANKI_MODEL_ID,
        "Study Bot Flashcards",
        fields=[{"name": "Front"}, {"name": "Back"}],
        templates=[
            {
                "name": "Card 1",
                "qfmt": "{{Front}}",
                "afmt": '{{FrontSide}}<hr id="answer">{{Back}}',
            }
        ],
    )
    # A random deck id per export so importing two decks never collides.
    deck = genanki.Deck(random.randrange(1 << 30, 1 << 31), title)
    for question, answer in cards:
        deck.add_note(
            genanki.Note(model=model, fields=[_field_html(question), _field_html(answer)])
        )

    # genanki only writes to a file path, so round trip through a temp file.
    tmp = tempfile.NamedTemporaryFile(suffix=".apkg", delete=False)
    try:
        tmp.close()
        genanki.Package(deck).write_to_file(tmp.name)
        return Path(tmp.name).read_bytes()
    finally:
        Path(tmp.name).unlink(missing_ok=True)
