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
| POST | `/api/chat` | Ask a question. Body: `question`, `approach` (`direct`, `hint`, `socratic`), optional `conversation_id`, optional `document_ids`. Returns `answer`, `sources`, `conversation_id`, `confidence` (0 to 100 faithfulness score, null when not applicable) and `retrieval_strength` (0 to 1 mean similarity of the retrieved chunks). |
| POST | `/api/generate` | Generate study material. Body: `material_type` (`summary`, `flashcards`, `faq`, `study_guide`) and `document_ids` (non empty). Returns the Markdown `content`, a `generation_id`, a suggested `filename` and `pdf_available`. |
| GET | `/api/generate/{id}/download?format=markdown\|pdf` | Download the generated material as a file. Markdown always works; PDF is best effort and returns 501 when no converter is available. |
| GET | `/api/documents` | List documents with status (`indexing`, `ready`, `error`). |
| POST | `/api/documents` | Multipart upload, PDF or PPTX only. Returns the record with status `indexing`; poll until `ready`. |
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

## Wiring the frontend

The React app keeps all API logic in `src/api/studyBot.js`. Swap the mock
bodies for fetch calls to this server, for example:

```js
const BASE = 'http://localhost:8000/api'

export async function sendMessage({ question, approach, documentIds, conversationId }) {
  const res = await fetch(`${BASE}/chat`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      question,
      approach,
      document_ids: documentIds,
      conversation_id: conversationId,
    }),
  })
  const data = await res.json()
  return {
    id: crypto.randomUUID(),
    role: 'bot',
    text: data.answer,
    sources: data.sources.map((s) => `${s.filename} (${s.location})`),
    conversationId: data.conversation_id,
  }
}
```

Uploads become a `FormData` POST to `/api/documents` followed by polling
`GET /api/documents/{id}` until the status is `ready`.

## Future work (out of scope for this pass)

- Evaluation framework: RAGAS, retrieval metrics.
- Authentication and multi user accounts.
