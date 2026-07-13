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
| POST | `/api/generate` | Generate study material. Body: `material_type` (`summary`, `flashcards`, `faq`, `study_guide`) and `document_ids` (non empty). Returns the Markdown `content`, a `generation_id`, a suggested `filename` and `pdf_available`. |
| GET | `/api/generate/{id}/download?format=markdown\|pdf` | Download the generated material as a file. Markdown always works; PDF is best effort and returns 501 when no converter is available. |
| GET | `/api/documents` | List documents with status (`indexing`, `ready`, `error`). |
| POST | `/api/documents` | Multipart upload, PDF or PPTX only, streamed to disk and capped at 50 MB (413 past that). Returns the record with status `indexing`; poll until `ready`. |
| GET | `/api/documents/{id}` | One document, for status polling. |
| DELETE | `/api/documents/{id}` | Remove a document and its chunks from the index. |
| GET | `/api/conversations` | List conversations. |
| POST | `/api/conversations` | Create a conversation. |
| GET | `/api/conversations/{id}` | A conversation with its messages. |

Each source is `{document_id, filename, location, number}`: one entry per
unique document, with the locations of the chunks used merged into a single
label (for example "pages 3, 7, 12") and `number` matching the [Sn] citation
markers in the answer text. When the tutor refuses because the answer is not
in the materials, `sources` is empty and `confidence` is null.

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

## Tests

```bash
pip install -r requirements.txt -r requirements-dev.txt
pytest
```

The suite is hermetic: every test runs against a throwaway `DATA_DIR`, the
Gemini key is blanked so a stray LLM call fails loudly rather than spending
quota, and the embedding model is never loaded. Nothing touches the real index
or records, and no network is needed.

`ruff check app/ tests/ eval/` lints. Both run on every push (`.github/workflows/ci.yml`).

## Evaluation

```bash
python -m eval.run --corpus data/uploads/<your-deck>.pptx
```

Scores retrieval (hit rate, recall@k, MRR), refusal behaviour swept across
similarity thresholds, and — with `--with-generation` — answer faithfulness.
Faithfulness reuses `confidence.faithfulness_score`, the same function behind
the live confidence badge, so the offline metric and the number shown to the
student are one construct rather than two that share a name.

This is how `MIN_SIMILARITY` was set: at its original 0.30 the threshold never
fired, because every out-of-scope question scored above it. See
[eval/README.md](eval/README.md) for the numbers.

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
