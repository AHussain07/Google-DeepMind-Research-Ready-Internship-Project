"""Figure descriptions, so diagram-only slides are searchable.

Lecture slides put their content in pictures. On the Internet and Cloud
Computing deck, 439 of 485 slides carry an image, 20% of slides extract to a
title and a slide number, and 15 slides extract to nothing at all and were
dropped from the index entirely. A slide reading "19 / Typical Hadoop Cluster"
next to a 1268x935 architecture diagram is, to a text-only pipeline, worse than
useless: it carries just enough of the topic to win a retrieval slot and
nothing to answer with.

This module reads those pictures once, at ingestion, and writes what they show
into the page's text before it is chunked and embedded.

Two design decisions worth stating:

**The page is rendered, not the embedded images.** A figure is usually several
overlapping images plus vector labels and a caption laid out together; slide 19
is three separate images covering 130% of the page area between them. Pulling
them out individually would hand the model fragments and throw away the layout,
the labels and the caption that make them mean something. Rendering the whole
slide keeps the figure intact, and it costs one call instead of three.

**A description is not the lecturer's words.** Every description is written
into the chunk behind a `[Figure]` marker so the tutor can see that this part of
its source is a machine's reading of a picture rather than text the lecturer
wrote. That distinction matters for a system whose entire promise is grounding:
a misread diagram should be visibly a misread diagram, not an invisible
fabrication attributed to the slides.
"""

from __future__ import annotations

import logging
from concurrent.futures import ThreadPoolExecutor

from ..config import get_settings
from . import llm

logger = logging.getLogger(__name__)

# Written into the chunk ahead of every description. Also what the tests and
# the retrieval evaluation look for when they need to tell figure-derived text
# from extracted text.
FIGURE_MARKER = "[Figure]"

DESCRIBER_SYSTEM_PROMPT = """You transcribe figures from university lecture slides so they can be searched and studied.

You will be given an image of one slide. The slide's ordinary text has already been extracted and indexed separately: its title, its bullet points, its body copy. Your job is only the part that extraction cannot reach, which is the figure.

Before writing anything, apply this test. Does the slide contain at least one of:

  a diagram, an architecture or network drawing, a flow chart, a sequence
  diagram, a graph or plot, a table, a screenshot, a code listing rendered as
  an image, a worked example, or a labelled illustration?

If it contains none of those, reply with exactly: NO FIGURE

Reply NO FIGURE even when the slide is visually busy. Company logos, product marks, mascots and characters, icons, clip art, borders, background patterns, and decorative pictures of laptops, offices or people are not figures, however large or colourful they are. A slide of bullet points next to a brand logo is a text slide, and its text is already indexed.

If the slide does contain a figure, write what that figure shows, for a student who cannot see it. Never repeat the slide's title or bullet points.

Rules:
1. Transcribe every piece of text that lives inside the figure exactly: box labels, node names, arrow labels, axis titles, legends, code, numbers and units. Text inside a diagram is part of the figure; text in a bullet list is not.
2. Name the components and say how they are connected: what points to what, what contains what, what order things happen in.
3. Say what kind of figure it is in the first few words: architecture diagram, flow chart, sequence diagram, graph, table, screenshot, photograph, bullet list.
4. Describe only what is visible. Do not explain the concept, do not add background knowledge, and do not infer anything the figure does not show.
5. If the figure is too small or blurred to read, say so plainly and describe whatever is legible.
6. If the slide carries no real figure, only a title, a logo or decoration, reply with exactly: NO FIGURE
7. Be compact: 40 to 120 words, no preamble, no markdown headings, no bullet points.

One exception, and it matters. Where the figure is a photograph of real equipment, a building, a server room or people, it illustrates the topic rather than teaching it. Write **one sentence of at most twenty words** saying what it is a photograph of, and stop. Do not describe lighting, flooring, cabling, ceilings, colours or background. A student revising cannot be asked a question about ceiling tiles, and every extra word makes the slide harder to find by making it look like it is about something it is not.

The test to apply throughout: could a student be asked an exam question that this description helps them answer? If yes, transcribe it in full. If no, one short sentence, or NO FIGURE.

You are transcribing, not teaching."""

# The model's way of saying the slide had nothing worth indexing.
_NOTHING_THERE = "NO FIGURE"


def _image_area_ratio(page) -> float:
    """How much of the page is covered by images, 0 to 1 (or more, when
    several images overlap). The cheap test for "is there a picture here".
    """
    rect = page.rect
    page_area = abs(rect.width * rect.height)
    if not page_area:
        return 0.0
    covered = 0.0
    for block in page.get_text("dict")["blocks"]:
        if block["type"] == 1:  # image block
            x0, y0, x1, y1 = block["bbox"]
            covered += abs((x1 - x0) * (y1 - y0))
    return covered / page_area


def worth_describing(page) -> bool:
    """True when a page's pictures are likely to carry content.

    Two ways to qualify, because they catch different slides:
      * the images cover a real share of the page, which is the diagram case; or
      * the page has almost no text but does have an image, which is the
        "slide is one screenshot" case that the area test can miss when the
        image sits in a corner.
    """
    settings = get_settings()
    ratio = _image_area_ratio(page)
    if ratio >= settings.vision_min_image_area:
        return True
    words = len(page.get_text().split())
    return bool(ratio) and words < settings.vision_sparse_text_words


def render_page(page) -> bytes:
    """One slide as JPEG bytes, at the configured zoom.

    JPEG rather than PNG: a rendered slide is ~1.9 MB as PNG and ~150 KB as
    JPEG, and the model reads the same pixels either way. Token cost depends on
    the dimensions, not the file size, so the zoom is what to tune if
    descriptions come back saying the diagram is unreadable.
    """
    import fitz

    zoom = get_settings().vision_zoom
    pixmap = page.get_pixmap(matrix=fitz.Matrix(zoom, zoom))
    return pixmap.tobytes("jpeg", jpg_quality=85)


class DescriptionFailed(RuntimeError):
    """The model could not be reached, after retries."""


def _describe(image_bytes: bytes, mime_type: str, label: str) -> str | None:
    """One description. None when the slide has no figure worth indexing.

    Raises DescriptionFailed when the call itself failed, which the caller
    counts. The distinction matters: "this slide is a bullet list" and "Gemini
    was overloaded" both used to end up as a silently undescribed page, and only
    one of them means the index is incomplete.
    """
    try:
        text = llm.describe_image(
            image_bytes=image_bytes,
            mime_type=mime_type,
            system_prompt=DESCRIBER_SYSTEM_PROMPT,
            user_prompt=f"This is {label}. Transcribe its figure.",
        )
    except Exception as error:
        raise DescriptionFailed(f"{label}: {error}") from error

    text = (text or "").strip()
    if not text or text.upper().startswith(_NOTHING_THERE):
        return None
    return f"{FIGURE_MARKER} {text}"


def _describe_many(jobs: list[tuple[int, bytes, str, str]]) -> dict[int, str]:
    """Describe a batch of already-rendered images, keyed by page number.

    Threaded because a deck is hundreds of pages and each call is a couple of
    seconds; the worker count is deliberately small so a free-tier key is not
    driven straight into a rate limit.
    """
    settings = get_settings()
    if not jobs:
        return {}

    described: dict[int, str] = {}
    failures: list[str] = []
    # Set once the day's allowance is gone. Every remaining page then returns
    # immediately instead of making a call that is certain to fail: a 485 page
    # deck would otherwise spend several minutes rediscovering the same 429.
    out_of_quota: list[str] = []

    def describe_one(number, image, mime, label):
        if out_of_quota:
            raise DescriptionFailed(f"{label}: skipped, quota already exhausted")
        try:
            return _describe(image, mime, label)
        except DescriptionFailed as error:
            if isinstance(error.__cause__, llm.QuotaExhaustedError):
                out_of_quota.append(str(error.__cause__))
            raise

    workers = max(1, min(settings.vision_workers, len(jobs)))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {
            pool.submit(describe_one, number, image, mime, label): number
            for number, image, mime, label in jobs
        }
        for future in futures:
            number = futures[future]
            try:
                result = future.result()
            except DescriptionFailed as error:
                failures.append(str(error))
                continue
            except Exception:  # pragma: no cover - defensive
                logger.exception("Figure description failed for page %d", number)
                failures.append(f"page {number}")
                continue
            if result:
                described[number] = result

    skipped = len(jobs) - len(described) - len(failures)
    if out_of_quota:
        logger.warning(
            "Stopped describing figures after %d of %d pages: %s "
            "The document is being indexed WITHOUT its remaining diagrams; "
            "re-run scripts.reindex for it once the quota is back.",
            len(described), len(jobs), out_of_quota[0],
        )
    elif failures:
        # A warning, not an info line: the document is about to be indexed with
        # holes in it, and the operator needs to know to run it again.
        logger.warning(
            "Described %d of %d figures, %d had no figure, and %d FAILED and were "
            "indexed without their diagram. First failure: %.160s",
            len(described), len(jobs), skipped, len(failures), failures[0],
        )
    else:
        logger.info(
            "Described %d of %d candidate figures (%d had no figure)",
            len(described), len(jobs), skipped,
        )
    return described


def describe_pdf_figures(doc) -> dict[int, str]:
    """{page number (1-based): description} for the pages worth describing."""
    if not get_settings().enable_image_descriptions:
        return {}

    jobs: list[tuple[int, bytes, str, str]] = []
    for number, page in enumerate(doc, start=1):
        if not worth_describing(page):
            continue
        try:
            image = render_page(page)
        except Exception:
            logger.exception("Could not render page %d; skipping its figure", number)
            continue
        jobs.append((number, image, "image/jpeg", f"page {number} of a lecture slide deck"))
    return _describe_many(jobs)


def describe_pptx_figures(presentation) -> dict[int, str]:
    """The same, for PowerPoint.

    A .pptx cannot be rendered without a copy of PowerPoint or LibreOffice, so
    here the pictures are pulled out individually and the largest one on each
    slide is described. Less faithful than the PDF path, which is a good reason
    to prefer exporting slides to PDF before uploading them.
    """
    settings = get_settings()
    if not settings.enable_image_descriptions:
        return {}

    jobs: list[tuple[int, bytes, str, str]] = []
    for number, slide in enumerate(presentation.slides, start=1):
        pictures = []
        for shape in slide.shapes:
            image = getattr(shape, "image", None)
            if image is None:
                continue
            try:
                pictures.append((len(image.blob), image.blob, image.content_type))
            except Exception:
                logger.exception("Could not read an image on slide %d", number)
        if not pictures:
            continue
        # Biggest by byte size, as a proxy for the one carrying the content:
        # decorative marks and logos are small.
        _, blob, content_type = max(pictures, key=lambda p: p[0])
        jobs.append((number, blob, content_type or "image/png", f"slide {number} of a lecture deck"))
    return _describe_many(jobs)
