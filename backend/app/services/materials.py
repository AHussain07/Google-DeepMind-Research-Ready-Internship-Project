"""Study material generation: Summary, Flashcards, FAQ and Study Guide.

The material is built from the selected documents' indexed chunks, generated
as Markdown by Gemini under the same no-outside-knowledge rule as the tutor,
and kept in memory so it can be downloaded as Markdown or, best effort, PDF.
"""

import importlib.util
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
    "concept_map": "Concept map",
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


# A run of identical punctuation this long is never something the prompts ask
# for: the longest they use is the FAQ's 28 character rule. Anything past it is
# the model looping on one character, which has been seen on the study guide's
# table separator row (a single line of 66,000 dashes that swallowed the
# definitions written after it and turned the PDF into 13 pages of nothing).
_DEGENERATE_RUN = re.compile(r"([-=_.*~#|─━])\1{39,}")


# Mermaid wants every node written as an id with its text in brackets, e.g.
# OS[Operating system]. The model mostly does that, but on long definitions it
# still occasionally drops a bare quoted string where a node belongs:
#
#     PLAG -->|is| "Using another person's ideas without credit"
#
# The prompt says not to, twice, and it still happens on roughly one edge in a
# hundred, so it is repaired here instead. Deterministic beats a third rule the
# model may or may not follow, and this cannot regress the way a prompt can.
_MERMAID_BLOCK = re.compile(r"(```mermaid\r?\n)(.*?)(```)", re.DOTALL)
# A quoted string standing where a node should be: at the start of a line, or
# straight after an arrow or an edge label.
_BARE_QUOTED_NODE = re.compile(
    r'(^[ \t]*|-{1,3}>\|[^|]*\|[ \t]*|-{1,3}>[ \t]*)"([^"\n]+)"', re.MULTILINE
)


def _repair_mermaid_nodes(block: str) -> str:
    """Give every bare quoted string in one diagram a proper node id."""
    ids: dict[str, str] = {}

    def replace(match: re.Match) -> str:
        prefix, text = match.group(1), match.group(2)
        # The same text on both ends of an edge is the same node, so it keeps
        # the same id and the diagram stays connected.
        node_id = ids.setdefault(text, f"N{len(ids) + 1}")
        return f'{prefix}{node_id}["{text}"]'

    return _BARE_QUOTED_NODE.sub(replace, block)


def _normalise_generated(content: str) -> str:
    """Repair the two things generated material gets wrong often enough to
    matter: degenerate character runs, and Mermaid nodes without ids."""
    repaired, replaced = _DEGENERATE_RUN.subn(lambda m: m.group(1) * 8, content)
    if replaced:
        logger.warning(
            "Collapsed %d degenerate character run(s) in generated material", replaced
        )

    fixed = 0

    def fix_block(match: re.Match) -> str:
        nonlocal fixed
        body = _repair_mermaid_nodes(match.group(2))
        if body != match.group(2):
            fixed += 1
        return f"{match.group(1)}{body}{match.group(3)}"

    repaired = _MERMAID_BLOCK.sub(fix_block, repaired)
    if fixed:
        logger.info("Gave bare quoted Mermaid nodes an id in %d diagram(s)", fixed)
    return repaired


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
    content = _normalise_generated(content)

    generation_id = new_id()
    date = datetime.now(UTC).strftime("%Y-%m-%d")
    filename = f"{material_type.replace('_', '-')}-{date}"
    record = {
        "generation_id": generation_id,
        "material_type": material_type,
        "content": content,
        "filename": filename,
        "pdf_available": pdf_available(),
        # Anki export only makes sense for flashcards, and only when the cards
        # in this particular output actually parse. Reporting it from "genanki
        # is installed" alone offered the student a button that answered 501.
        "apkg_available": (
            material_type == "flashcards"
            and apkg_available()
            and bool(parse_flashcards(content))
        ),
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
_RULE = re.compile(r"^\s*([-*_])\s*(\1\s*){2,}$")
_TABLE_DIVIDER = re.compile(r"^\s*\|?[\s:|-]+\|[\s:|-]*$")

# The material prompts ask for these markers by name (the FAQ's question and
# key point icons, the study guide's callouts). No text font carries the colour
# emoji among them, so they are turned into something a PDF can show instead of
# arriving as "?". The words that follow each one carry the meaning, which is
# why most simply go away.
_EMOJI_SUBSTITUTES = {
    "\u2753": "Q:",  # the FAQ question marker
    "\U0001f4a1": "",  # the "Key Idea" callout
    "\u26a0\ufe0f": "!",  # the "Common Mistake" callout
    "\u26a0": "!",
    "\U0001f4dd": "",  # the "Remember" callout
    "\ufe0f": "",  # stray variation selectors
}

# Only used when no Unicode font could be found and the text has to survive as
# latin-1: the checklist boxes, tick marks and rules the prompts rely on all
# have a readable ASCII stand in.
_ASCII_SUBSTITUTES = {
    "\u2500": "-",
    "\u2501": "-",
    "\u2713": "-",
    "\u2714": "-",
    "\u25a1": "[ ]",
    "\u2610": "[ ]",
    "\u2022": "-",
    "\u2018": "'",
    "\u2019": "'",
    "\u201c": '"',
    "\u201d": '"',
    "\u2013": "-",
    "\u2014": "-",
    "\u2026": "...",
    "\u00a0": " ",
}

# Unicode TTFs to register with fpdf2, best first. matplotlib ships DejaVu and
# rides along with sentence-transformers, so it is usually there; the rest are
# the standard system font locations.
_MONO_FALLBACK = "Courier"


def _font_candidates() -> list[tuple[Path, Path, Path | None]]:
    """(regular, bold, mono) font paths to try, in order of preference."""
    pairs: list[tuple[Path, Path, Path | None]] = []
    spec = importlib.util.find_spec("matplotlib")  # located without importing it
    if spec and spec.origin:
        ttf = Path(spec.origin).parent / "mpl-data" / "fonts" / "ttf"
        pairs.append((ttf / "DejaVuSans.ttf", ttf / "DejaVuSans-Bold.ttf", ttf / "DejaVuSansMono.ttf"))
    dejavu = Path("/usr/share/fonts/truetype/dejavu")
    pairs += [
        (dejavu / "DejaVuSans.ttf", dejavu / "DejaVuSans-Bold.ttf", dejavu / "DejaVuSansMono.ttf"),
        (Path(r"C:\Windows\Fonts\arial.ttf"), Path(r"C:\Windows\Fonts\arialbd.ttf"), Path(r"C:\Windows\Fonts\consola.ttf")),
        (Path(r"C:\Windows\Fonts\segoeui.ttf"), Path(r"C:\Windows\Fonts\segoeuib.ttf"), None),
        (
            Path("/System/Library/Fonts/Supplemental/Arial.ttf"),
            Path("/System/Library/Fonts/Supplemental/Arial Bold.ttf"),
            Path("/System/Library/Fonts/Menlo.ttc"),
        ),
    ]
    return pairs


def _register_unicode_font(pdf) -> tuple[str, str] | None:
    """Register a Unicode family with the document and return (body, mono)
    font names, or None when only the latin-1 core fonts are available."""
    for regular, bold, mono in _font_candidates():
        if not regular.exists():
            continue
        try:
            pdf.add_font("Body", "", str(regular))
            pdf.add_font("Body", "B", str(bold if bold.exists() else regular))
            if mono and mono.exists() and mono.suffix.lower() == ".ttf":
                pdf.add_font("Mono", "", str(mono))
                return "Body", "Mono"
            return "Body", _MONO_FALLBACK
        except Exception:
            logger.exception("Could not register %s, trying the next font", regular)
    return None


def _plain(line: str, unicode_font: bool = False) -> str:
    """Strip inline Markdown markers and make the text printable.

    With a Unicode font registered only the colour emoji need replacing.
    Without one the text has to reach latin-1, so the prompts' rules, ticks and
    checklist boxes are transliterated first rather than becoming "?".
    """
    # Inline code is set aside before the emphasis markers are stripped. The
    # shell material is full of `*` and `rm *`, and stripping emphasis first
    # read those asterisks as an italic span and deleted them.
    spans: list[str] = []

    def stash(match: re.Match) -> str:
        spans.append(match.group(1))
        return f"\x00{len(spans) - 1}\x00"

    line = _CODE.sub(stash, line)
    line = _BOLD.sub(r"\1", line)
    line = _ITALIC.sub(r"\1", line)
    line = re.sub(r"\x00(\d+)\x00", lambda m: spans[int(m.group(1))], line)

    marked = line
    for source, target in _EMOJI_SUBSTITUTES.items():
        line = line.replace(source, target)
    # Dropping a marker off the front of a callout leaves the label indented by
    # a stray space. Nested list items are left alone: their indentation was
    # there before the substitution.
    if line != marked and not marked[:1].isspace():
        line = line.lstrip()

    if unicode_font:
        return line
    for source, target in _ASCII_SUBSTITUTES.items():
        line = line.replace(source, target)
    return line.encode("latin-1", "replace").decode("latin-1")


def _split_table_row(line: str) -> list[str]:
    return [cell.strip() for cell in line.strip().strip("|").split("|")]


def _pdf_via_fpdf(markdown_text: str, title: str, FPDF, XPos, YPos) -> bytes:
    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=18)
    pdf.add_page()

    fonts = _register_unicode_font(pdf)
    unicode_font = fonts is not None
    body, mono = fonts if fonts else ("Helvetica", _MONO_FALLBACK)
    if not unicode_font:
        logger.info("No Unicode font found; the PDF falls back to latin-1 text")

    # new_x=LMARGIN is essential: multi_cell defaults to new_x=RIGHT, which
    # leaves the cursor at the right margin so the next full width cell has
    # no room and fpdf spins forever looking for space. wrapmode="CHAR"
    # lets long unbreakable tokens (URLs, email addresses) wrap mid word.
    cell_args = {"new_x": XPos.LMARGIN, "new_y": YPos.NEXT, "wrapmode": "CHAR"}

    def write(text: str, size: int = 11, style: str = "", height: int = 6) -> None:
        pdf.set_font(body, style, size)
        pdf.multi_cell(0, height, _plain(text, unicode_font), **cell_args)

    write(title, size=18, style="B", height=9)
    pdf.ln(2)

    lines = markdown_text.splitlines()
    index = 0
    while index < len(lines):
        line = lines[index].rstrip()
        stripped = line.lstrip()
        index += 1

        if not stripped:
            pdf.ln(3)
            continue

        # Fenced code (the flashcards prompt asks for Mermaid diagrams): print
        # the source in a monospaced block without the fence markers.
        if stripped.startswith("```"):
            block = []
            while index < len(lines) and not lines[index].lstrip().startswith("```"):
                block.append(lines[index])
                index += 1
            index += 1  # the closing fence
            pdf.set_font(mono, "", 9)
            for code_line in block:
                text = _plain(code_line, unicode_font and mono != _MONO_FALLBACK)
                if mono == _MONO_FALLBACK:
                    text = text.encode("latin-1", "replace").decode("latin-1")
                pdf.multi_cell(0, 5, text, **cell_args)
            pdf.ln(2)
            continue

        # A Markdown table: header, divider, then rows until the block ends.
        if stripped.startswith("|") and index < len(lines) and _TABLE_DIVIDER.match(lines[index]):
            header = _split_table_row(stripped)
            index += 1  # the divider
            rows = [header]
            while index < len(lines) and lines[index].lstrip().startswith("|"):
                cells = _split_table_row(lines[index])
                cells = (cells + [""] * len(header))[: len(header)]  # keep it rectangular
                rows.append(cells)
                index += 1
            pdf.set_font(body, "", 10)
            try:
                with pdf.table() as table:
                    for cells in rows:
                        row = table.row()
                        for cell in cells:
                            row.cell(_plain(cell, unicode_font))
            except Exception:
                logger.exception("Table layout failed, writing the rows as text")
                for cells in rows:
                    write(" | ".join(cells), size=10)
            pdf.ln(2)
            continue

        if _RULE.match(stripped):
            pdf.ln(2)
            pdf.set_draw_color(180, 180, 180)
            pdf.line(pdf.l_margin, pdf.get_y(), pdf.w - pdf.r_margin, pdf.get_y())
            pdf.ln(3)
            continue

        if stripped.startswith("#### "):
            write(stripped[5:], size=11, style="B")
        elif stripped.startswith("### "):
            write(stripped[4:], size=12, style="B")
        elif stripped.startswith("## "):
            write(stripped[3:], size=14, style="B")
        elif stripped.startswith("# "):
            write(stripped[2:], size=16, style="B")
        elif stripped.startswith(("- ", "* ", "+ ")):
            write("- " + stripped[2:])
        else:
            write(line)
    return bytes(pdf.output())


# --- Anki export (.apkg), best effort ----------------------------------------
# genanki turns the generated question and answer pairs into an Anki deck the
# student can import. Like the PDF backends it is optional; when genanki is
# missing the frontend hides the Anki button.

# A fixed model id keeps re-imports updating the same note type rather than
# piling up duplicates in the student's Anki collection. genanki requires ids
# in the 32 bit range.
_ANKI_MODEL_ID = 1607392319

# The flashcards prompt asks for "## Flashcard n / **Question** / **Answer**",
# so that is the shape parsed here. A card ends at the next heading, the rule
# between cards, or the next question, which keeps multi line answers and the
# Mermaid diagram some cards carry intact.
_FLASHCARD_RE = re.compile(
    r"\*\*Question:?\*\*[ \t]*\n+(?P<q>.+?)\n+[ \t]*\*\*Answer:?\*\*[ \t]*\n+(?P<a>.+?)"
    r"(?=\n[ \t]*(?:#{1,6}[ \t]|[-*_]{3,}[ \t]*$|\*\*Question:?\*\*)|\Z)",
    re.DOTALL | re.MULTILINE,
)

# An earlier prompt asked for "**Qn:** ... / **An:** ..." on one line each.
# Kept as a fallback so material generated against that wording still exports.
_FLASHCARD_INLINE_RE = re.compile(
    r"\*\*Q\d+:\*\*\s*(?P<q>.+?)\s*\n+\s*\*\*A\d+:\*\*\s*(?P<a>.+?)"
    r"(?=\n\s*\*\*Q\d+:\*\*|\Z)",
    re.DOTALL,
)


def apkg_available() -> bool:
    return _load_genanki() is not None


def parse_flashcards(markdown_text: str) -> list[tuple[str, str]]:
    """Extract (question, answer) pairs from the flashcards Markdown."""
    for pattern in (_FLASHCARD_RE, _FLASHCARD_INLINE_RE):
        cards = [
            (match.group("q").strip(), match.group("a").strip())
            for match in pattern.finditer(markdown_text)
        ]
        if cards:
            return cards
    return []


def _load_markdown_lib():
    """The Markdown renderer, which is a hard requirement rather than part of
    the optional WeasyPrint pair it used to be imported with."""
    try:
        import markdown as markdown_lib

        return markdown_lib
    except Exception:
        return None


def _field_html(text: str) -> str:
    """Render a card field's Markdown to the HTML Anki stores in a field."""
    markdown_lib = _load_markdown_lib()
    if markdown_lib is not None:
        # fenced_code keeps a card's Mermaid diagram as a readable code block
        # rather than one run-on line; Anki cannot draw it, but the source is
        # still there to read.
        return markdown_lib.markdown(text, extensions=["fenced_code", "tables"])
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
