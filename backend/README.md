# Study Bot backend

FastAPI backend for the RAG study tutor. It ingests PDF and PPTX study
material, retrieves relevant chunks with BGE-M3 embeddings and FAISS, and
answers questions with Gemini in three tutoring modes: Direct, Hint based and
Socratic. Answers are grounded strictly in the uploaded material and every
answer returns the sources it used.

## Setup

From the `backend/` directory:

```bash
python -m venv .venv
.venv\Scripts\activate        # Windows
pip install -r requirements.txt

copy .env.example .env        # then put your real key in .env
```

Set `GEMINI_API_KEY` in `.env`. Get a key from https://aistudio.google.com/apikey.

## Run

```bash
uvicorn app.main:app --reload --port 8000
```

Interactive docs at http://localhost:8000/docs.

Notes:
- The first run downloads the BGE-M3 model weights (about 2 GB). It loads in
  the background at startup, so the API responds immediately, but the first
  document upload waits until the model is ready.
- CORS allows `http://localhost:5173` (the Vite dev server) by default.
  Change `ALLOWED_ORIGINS` in `.env` if the frontend runs elsewhere.
- Uploads, the FAISS index and all records persist in `data/` and survive a
  restart.

## Endpoints

| Method | Path | Purpose |
| --- | --- | --- |
| POST | `/api/chat` | Ask a question. Body: `question`, `approach` (`direct`, `hint`, `socratic`), optional `conversation_id`, optional `document_ids`. Returns `answer`, `sources`, `conversation_id`, `title` (the conversation's name, which the backend derives from the first question), `confidence` (0 to 100 faithfulness score, null when not applicable) and `retrieval_strength` (0 to 1 mean similarity of the retrieved chunks). |
| POST | `/api/chat/stream` | The same answer, streamed as Server-Sent Events. Emits `start` (carrying the `conversation_id`), then `token` events as the model generates, then one `done` event with `answer`, `sources`, `confidence`, `retrieval_strength` and `title`. Failures after the stream opens arrive as an `error` event, since the status code is already sent. This is what the frontend uses. |
| POST | `/api/generate` | Generate study material. Body: `material_type` (`summary`, `flashcards`, `faq`, `study_guide`, `concept_map`) and `document_ids` (non empty). Returns the Markdown `content`, a `generation_id`, a suggested `filename` and `pdf_available`. Flashcards and concept maps may contain Mermaid diagrams, which the frontend draws and the PDF prints as source. |
| GET | `/api/generate/{id}/download?format=markdown\|pdf\|apkg` | Download the generated material as a file. Markdown always works; PDF and the Anki deck (`apkg`, flashcards only) are best effort and return 501 when the converter is not installed. `pdf_available` and `apkg_available` on the generate response say which are offered. |
| GET | `/api/documents` | List documents with status (`indexing`, `ready`, `error`). |
| POST | `/api/documents` | Multipart upload, PDF or PPTX only, streamed to disk and capped at 50 MB (413 past that). Returns the record with status `indexing`; poll until `ready`. |
| GET | `/api/documents/{id}` | One document, for status polling. |
| DELETE | `/api/documents/{id}` | Remove a document and its chunks from the index. |
| GET | `/api/conversations` | List conversations. |
| POST | `/api/conversations` | Create a conversation. |
| GET | `/api/conversations/{id}` | A conversation with its messages. |
| DELETE | `/api/conversations/{id}` | Delete a conversation and its messages. |
| GET | `/api/health` | Liveness probe. The frontend polls it at startup so it can attach the moment the backend binds its port. |

Each source is `{document_id, filename, location, number}`: one entry per
unique document, with the locations of the chunks used merged into a single
label (for example "pages 3, 7, 12") and `number` matching the [Sn] citation
markers in the answer text. When the tutor refuses because the answer is not
in the materials, `sources` is empty and `confidence` is null.

## Figure descriptions

Lecture slides put their content in pictures, and a text-only pipeline cannot
see any of it. On the Internet and Cloud Computing deck, 439 of 485 slides carry
an image, one slide in five extracts to nothing but a title and a slide number,
and 15 slides extracted to nothing at all and were silently dropped from the
index.

With `ENABLE_IMAGE_DESCRIPTIONS=true` (the default), ingestion renders each
picture-bearing slide and writes what it shows into that page's text before
chunking. A slide that used to index as `"19\nTypical Hadoop Cluster"` now also
carries a transcription of the diagram beside it, so the diagram is searchable
and the slide can be cited.

- **The page is rendered, not the embedded images.** A figure is usually several
  overlapping pictures plus labels and a caption laid out together; extracting
  them individually hands the model fragments and throws away the layout.
- **Only pages that need it.** A page qualifies when its images cover
  `VISION_MIN_IMAGE_AREA` of it, or when it has an image and fewer than
  `VISION_SPARSE_TEXT_WORDS` words of its own. On the deck above that selects
  273 of 485 pages, skipping the 212 that already have usable text.
- **Text slides are skipped by the model too.** The describer is told to return
  `NO FIGURE` for slides that are bullet points next to a logo, and to give
  photographs one short sentence rather than an inventory of the ceiling tiles.
- **Best effort.** A vision model that is rate limited, unavailable or unhelpful
  degrades to exactly the text-only behaviour the pipeline had before. It never
  fails an upload.

Cost is one model call per qualifying page, once, at upload: about 270 calls and
roughly £0.15 for a ten-lecture module. That is well over a day's allowance on
the Gemini free tier, which is why it can be turned off.

### Rate limits and retries

Every Gemini call goes through one retry wrapper, because ingestion fires
hundreds back to back and a single 503 used to mean a slide was quietly indexed
without its diagram — the caller degrades gracefully, so nothing looked wrong.
Transient failures (429 rate limit, 5xx, dropped connections) are retried up to
four times, honouring the server's own "retry in Ns" hint where it gives one and
backing off exponentially where it does not, capped at 30s inside one request.

A *daily* free-tier quota is the exception. It is also a 429, but it is the one
that will still be a 429 in thirty seconds, so it raises `QuotaExhaustedError`
at once with the reset time rather than spending minutes rediscovering it for
every remaining page.

### Applying it to documents already uploaded

Ingestion runs once, at upload, so turning this on does nothing for a corpus
already in the index. Rebuild it in place — same document ids, so existing
conversations keep citing correctly:

```bash
cd backend
.venv/Scripts/python.exe -m scripts.reindex              # dry run: pages, cost, time
.venv/Scripts/python.exe -m scripts.reindex --yes        # rebuild every document
.venv/Scripts/python.exe -m scripts.reindex --yes --filter Hadoop
```

### The honesty caveat

A figure description is a machine's reading of a picture, not the lecturer's
words. Every one is written into the chunk behind a `[Figure]` marker so that
distinction survives into the context the tutor sees, and a misread diagram is
visibly a misread diagram rather than an invisible fabrication attributed to the
slides. It is still a real risk: the tutor will cite a figure description as
confidently as it cites extracted text, and the confidence score cannot tell
them apart. Spot-check the descriptions on a deck before trusting them for
assessment-critical revision.

## Instructor Prompt Manual

The tutor's behaviour rules, and what enforces and measures each one, are documented in
[docs/INSTRUCTOR_MANUAL.md](../docs/INSTRUCTOR_MANUAL.md). A module instructor can add
their own rules by copying `docs/instructor_manual.example.md` to
`data/instructor_manual.md`; the file is read on the next question with no restart, and
its contents are appended to every tutoring and material prompt. Deleting it restores
the shipped behaviour. The grounding rules (use only the uploaded material, cite it,
refuse when it is not there) are not overridable from that file.

Confidence is a faithfulness score: after each answer, one verification call
breaks the answer into claims and checks each against the retrieved context
(the same construct as the RAGAS faithfulness metric). Turn it off with
`ENABLE_CONFIDENCE=false` to save latency and quota. `MIN_SIMILARITY` sets
the retrieval floor below which the tutor refuses, and `DEBUG_TIMING=true`
logs per request timings.

Answering therefore costs two Gemini calls, one to write the answer and one to
score it. `/api/chat` waits for both before replying; `/api/chat/stream` sends
the answer as it is generated and scores it afterwards, so the student starts
reading at roughly the halfway point (measured on the sample deck: first token
at 3.8s, fully scored at 7.7s) instead of watching a spinner for the lot.

## Tests and linting

```bash
pip install -r requirements.txt -r requirements-dev.txt
ruff check app/ tests/
pytest -q
```

The suite runs against a throwaway `DATA_DIR`, so it never touches the real
uploads, index or records. It needs no network: the Gemini key is blanked so a
stray call fails loudly rather than spending quota, and the embedder is never
loaded. Tests that genuinely need either are marked `llm` or `embeddings` and
are deselected in CI with `-m "not llm and not embeddings"`.

Both run on every push (`.github/workflows/ci.yml`).

## Evaluation

The measurement suite lives in [evaluation/](../evaluation/) at the repo root,
not here: it imports this package but is not part of the serving path, and its
judge runs on a different provider. See
[evaluation/README.md](../evaluation/README.md).

## Known trade-offs

- **The record store rewrites its whole JSON file on every message.**
  `RecordStore._save()` re-serialises every document and conversation on each
  append, and `VectorStore._save()` rewrites the entire FAISS index on each add.
  Both are correct and durable, and both are O(n) per write. At coursework scale
  (tens of documents, hundreds of messages) this is imperceptible; it would not
  survive real multi-user load, where the records belong in SQLite and the index
  in a store that supports incremental persistence.
- **Generated materials live in memory.** They are capped at 50 and evicted
  oldest-first, so a download link does not survive a restart. The frontend
  offers the download immediately rather than storing the link.
- **No authentication or rate limiting.** Any caller can spend the Gemini quota.
  Acceptable for a locally run single-user project, not for deployment.
- **The similarity threshold is tuned on one deck.** The in-scope and
  out-of-scope score distributions separate by only 0.051 there. A broader
  corpus could close that gap, and the sweep should be re-run rather than the
  threshold assumed to transfer.
