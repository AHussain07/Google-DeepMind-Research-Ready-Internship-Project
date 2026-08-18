"""Shared test fixtures.

Every test runs against a throwaway DATA_DIR, so the suite never touches the
real uploads, FAISS index or records. The environment is set before the app is
imported because pydantic-settings reads it at class definition time, and the
module singletons in services.store are reset between tests so state never
leaks from one test into the next.

Nothing here needs a network: the Gemini key is blanked and the embedder is
never loaded. Tests that genuinely need either are marked `llm` or
`embeddings` and are deselected in CI.
"""

import os
import tempfile
from pathlib import Path

import pytest

# Must happen before `app.config` is imported anywhere.
os.environ["DATA_DIR"] = tempfile.mkdtemp(prefix="studybot-test-")
os.environ["EAGER_LOAD_EMBEDDINGS"] = "false"
os.environ["ALLOWED_ORIGINS"] = "http://localhost:5173"
# Blank the key so a stray LLM call fails loudly instead of silently spending
# real Gemini quota during a test run.
os.environ["GEMINI_API_KEY"] = ""

from fastapi.testclient import TestClient  # noqa: E402

from app.config import get_settings  # noqa: E402
from app.main import app  # noqa: E402
from app.services import materials, store  # noqa: E402


@pytest.fixture(autouse=True)
def isolated_data_dir(tmp_path: Path):
    """Give each test its own empty data directory and fresh stores."""
    os.environ["DATA_DIR"] = str(tmp_path)
    get_settings.cache_clear()

    # Drop the cached singletons so they rebuild against the new directory.
    store._vector_store = None
    store._record_store = None
    materials._generations.clear()

    get_settings()  # recreates the uploads directory
    yield tmp_path

    store._vector_store = None
    store._record_store = None
    materials._generations.clear()
    get_settings.cache_clear()


@pytest.fixture
def client(isolated_data_dir):
    with TestClient(app) as test_client:
        yield test_client


@pytest.fixture
def sample_pdf(tmp_path: Path) -> Path:
    """A one-page PDF with known text, built on the fly so no binary fixture
    needs to live in the repo."""
    import fitz

    path = tmp_path / "sample.pdf"
    doc = fitz.open()
    page = doc.new_page()
    page.insert_text((72, 72), "Mitochondria are the powerhouse of the cell.")
    doc.save(path)
    doc.close()
    return path
