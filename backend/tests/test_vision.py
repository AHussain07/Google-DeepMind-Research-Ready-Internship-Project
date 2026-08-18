"""Figure descriptions during ingestion.

No network: `llm.describe_image` is replaced in every test. What is being
checked is the logic around the model call, which is where the failures would
be silent — a page wrongly skipped costs nothing visible, and a page wrongly
described costs a model call per upload.
"""

import fitz
import pytest

from app.config import get_settings
from app.services import ingestion, vision


def slide(tmp_path, name, text="", image_ratio=0.0, size=(720, 540)):
    """A one-page PDF with the given text and an image covering a share of it.

    Built with PyMuPDF rather than committed as a fixture so the geometry the
    selection logic keys on is explicit and adjustable.
    """
    path = tmp_path / name
    doc = fitz.open()
    page = doc.new_page(width=size[0], height=size[1])
    if text:
        # A textbox, not insert_text: a single unwrapped line runs off the page
        # and PyMuPDF extracts only the part that fits, so the word counts the
        # selection logic keys on would not be the ones the test intended.
        page.insert_textbox(fitz.Rect(40, 40, size[0] - 40, size[1] - 40), text, fontsize=11)
    if image_ratio:
        # A block of pixels covering `image_ratio` of the page.
        height = size[1] * image_ratio
        pixmap = fitz.Pixmap(fitz.csRGB, fitz.IRect(0, 0, 200, 200))
        pixmap.clear_with(128)
        page.insert_image(fitz.Rect(0, size[1] - height, size[0], size[1]), pixmap=pixmap)
    doc.save(path)
    doc.close()
    return path


@pytest.fixture
def described(monkeypatch):
    """Stub the vision call; returns the list of prompts it was asked about."""
    calls = []

    def fake(image_bytes, mime_type, system_prompt, user_prompt, temperature=0.0):
        calls.append(user_prompt)
        assert image_bytes, "an empty image was sent to the model"
        return "Architecture diagram showing a NameNode above three DataNodes."

    monkeypatch.setattr(vision.llm, "describe_image", fake)
    return calls


class TestSelection:
    """Which pages are worth paying a model call for."""

    def test_a_diagram_page_qualifies(self, tmp_path):
        with fitz.open(slide(tmp_path, "d.pdf", "Typical Hadoop Cluster", image_ratio=0.7)) as doc:
            assert vision.worth_describing(doc[0])

    def test_a_text_only_page_does_not(self, tmp_path):
        text = " ".join(["cloud computing is a model for delivery"] * 20)
        with fitz.open(slide(tmp_path, "t.pdf", text)) as doc:
            assert not vision.worth_describing(doc[0])

    def test_a_sparse_page_with_a_small_image_qualifies(self, tmp_path):
        """The screenshot-in-the-corner case: too small for the area test, but
        the slide plainly has no text of its own either."""
        with fitz.open(slide(tmp_path, "s.pdf", "HDFS", image_ratio=0.05)) as doc:
            page = doc[0]
            assert vision._image_area_ratio(page) < get_settings().vision_min_image_area
            assert vision.worth_describing(page)

    def test_a_wordy_page_with_a_small_image_does_not(self, tmp_path):
        """A decorative logo on a slide full of prose is not worth a call."""
        text = " ".join(["consistency availability partition tolerance"] * 20)
        with fitz.open(slide(tmp_path, "w.pdf", text, image_ratio=0.05)) as doc:
            assert not vision.worth_describing(doc[0])


class TestDescription:
    def test_the_description_is_marked_as_a_figure(self, tmp_path, described):
        with fitz.open(slide(tmp_path, "d.pdf", "Cluster", image_ratio=0.7)) as doc:
            figures = vision.describe_pdf_figures(doc)
        assert figures[1].startswith(vision.FIGURE_MARKER)
        assert "NameNode" in figures[1]

    def test_no_figure_means_nothing_is_indexed(self, tmp_path, monkeypatch):
        """The model's way of saying the slide was a title and a logo."""
        monkeypatch.setattr(
            vision.llm, "describe_image", lambda **kw: "NO FIGURE"
        )
        with fitz.open(slide(tmp_path, "d.pdf", "Agenda", image_ratio=0.7)) as doc:
            assert vision.describe_pdf_figures(doc) == {}

    def test_a_failing_model_does_not_break_ingestion(self, tmp_path, monkeypatch):
        """Ingestion has to survive an unavailable vision model: it falls back to
        exactly the text-only behaviour it had before."""
        def boom(**kwargs):
            raise RuntimeError("503 UNAVAILABLE")

        monkeypatch.setattr(vision.llm, "describe_image", boom)
        path = slide(tmp_path, "d.pdf", "Typical Hadoop Cluster", image_ratio=0.7)
        with fitz.open(path) as doc:
            assert vision.describe_pdf_figures(doc) == {}
        # And the page still reaches the index on its own text.
        assert ingestion.extract_pdf(str(path)) == [("page 1", "Typical Hadoop Cluster")]

    def test_a_failure_is_reported_not_swallowed(self, tmp_path, monkeypatch, caplog):
        """A 503 leaves the index missing a diagram, which must not look the
        same as a slide that simply had no diagram on it."""
        monkeypatch.setattr(
            vision.llm, "describe_image",
            lambda **kw: (_ for _ in ()).throw(RuntimeError("503 UNAVAILABLE")),
        )
        with (
            fitz.open(slide(tmp_path, "d.pdf", "Cluster", image_ratio=0.7)) as doc,
            caplog.at_level("WARNING"),
        ):
            vision.describe_pdf_figures(doc)
        assert "FAILED" in caplog.text

    def test_no_figure_is_not_reported_as_a_failure(self, tmp_path, monkeypatch, caplog):
        monkeypatch.setattr(vision.llm, "describe_image", lambda **kw: "NO FIGURE")
        with (
            fitz.open(slide(tmp_path, "d.pdf", "Agenda", image_ratio=0.7)) as doc,
            caplog.at_level("WARNING"),
        ):
            vision.describe_pdf_figures(doc)
        assert "FAILED" not in caplog.text

    def test_the_switch_turns_it_off(self, tmp_path, monkeypatch, described):
        monkeypatch.setenv("ENABLE_IMAGE_DESCRIPTIONS", "false")
        get_settings.cache_clear()
        try:
            with fitz.open(slide(tmp_path, "d.pdf", "Cluster", image_ratio=0.7)) as doc:
                assert vision.describe_pdf_figures(doc) == {}
            assert described == [], "a model call was made with the feature off"
        finally:
            get_settings.cache_clear()


class TestIngestion:
    def test_a_figure_is_appended_to_its_page(self, tmp_path, described):
        path = slide(tmp_path, "d.pdf", "Typical Hadoop Cluster", image_ratio=0.7)
        (location, text), = ingestion.extract_pdf(str(path))
        assert location == "page 1"
        assert text.startswith("Typical Hadoop Cluster")
        assert vision.FIGURE_MARKER in text
        assert "NameNode" in text

    def test_a_diagram_only_slide_is_no_longer_dropped(self, tmp_path, described):
        """The fix that matters most: 15 slides in the real corpus extract to
        nothing and never reached the index at all."""
        path = slide(tmp_path, "d.pdf", "", image_ratio=0.8)
        pages = ingestion.extract_pdf(str(path))
        assert len(pages) == 1
        assert pages[0][0] == "page 1"
        assert "NameNode" in pages[0][1]

    def test_page_numbering_survives_skipped_pages(self, tmp_path, described):
        """A described figure has to land on the page it came from, or every
        citation the tutor gives for it points at the wrong slide."""
        path = tmp_path / "deck.pdf"
        doc = fitz.open()
        doc.new_page(width=720, height=540)  # page 1: blank, no text, no image
        page2 = doc.new_page(width=720, height=540)
        page2.insert_text((40, 40), "Intro")  # page 2: text only
        page3 = doc.new_page(width=720, height=540)
        page3.insert_text((40, 40), "Cluster")
        pixmap = fitz.Pixmap(fitz.csRGB, fitz.IRect(0, 0, 200, 200))
        pixmap.clear_with(128)
        page3.insert_image(fitz.Rect(0, 100, 720, 540), pixmap=pixmap)  # page 3: figure
        doc.save(path)
        doc.close()

        pages = dict(ingestion.extract_pdf(str(path)))
        assert "page 1" not in pages  # still nothing there at all
        assert vision.FIGURE_MARKER not in pages["page 2"]
        assert vision.FIGURE_MARKER in pages["page 3"]


class TestQuotaExhaustion:
    """The free tier allows 20 requests a day, and a slide deck wants hundreds.

    Running out mid-deck is the normal case there, so it has to be fast and
    loud: fast because a 485 page deck would otherwise spend minutes
    rediscovering the same 429, and loud because the document gets indexed with
    holes in it and someone has to know to run it again.
    """

    # Verbatim from a live run, so the parser is tested against what Gemini
    # actually says rather than a paraphrase of it.
    QUOTA_ERROR = (
        "429 RESOURCE_EXHAUSTED. Quota exceeded for metric: "
        "generativelanguage.googleapis.com/generate_content_free_tier_requests, "
        "limit: 20, model: gemini-2.5-flash. Please retry in 36.7s."
    )

    def _out_of_quota(self, monkeypatch, calls):
        """Make every description attempt fail the way an exhausted key does.

        Routed through the real _with_retry so the test covers the actual
        retry-and-classify path, not a stub of it.
        """
        def exhausted(**kwargs):
            calls.append(kwargs["user_prompt"])
            raise RuntimeError(self.QUOTA_ERROR)

        monkeypatch.setattr(
            vision.llm, "describe_image",
            lambda **kw: vision.llm._with_retry(lambda: exhausted(**kw), what="Image description"),
        )

    def test_the_batch_stops_instead_of_retrying_every_page(self, tmp_path, monkeypatch):
        calls = []
        self._out_of_quota(monkeypatch, calls)
        monkeypatch.setenv("VISION_WORKERS", "1")
        get_settings.cache_clear()
        try:
            path = tmp_path / "deck.pdf"
            doc = fitz.open()
            pixmap = fitz.Pixmap(fitz.csRGB, fitz.IRect(0, 0, 200, 200))
            pixmap.clear_with(128)
            for _ in range(8):
                page = doc.new_page(width=720, height=540)
                page.insert_text((40, 40), "Cluster")
                page.insert_image(fitz.Rect(0, 100, 720, 540), pixmap=pixmap)
            doc.save(path)
            doc.close()

            with fitz.open(path) as opened:
                assert vision.describe_pdf_figures(opened) == {}
            # One page discovers the quota is gone; the other seven do not pay
            # for the discovery again.
            assert len(calls) == 1, f"made {len(calls)} calls after the quota was exhausted"
        finally:
            get_settings.cache_clear()

    def test_it_says_the_index_is_incomplete(self, tmp_path, monkeypatch, caplog):
        calls = []
        self._out_of_quota(monkeypatch, calls)
        with (
            fitz.open(slide(tmp_path, "d.pdf", "Cluster", image_ratio=0.7)) as doc,
            caplog.at_level("WARNING"),
        ):
            vision.describe_pdf_figures(doc)
        assert "WITHOUT its remaining diagrams" in caplog.text
        assert "daily free-tier allowance" in caplog.text
