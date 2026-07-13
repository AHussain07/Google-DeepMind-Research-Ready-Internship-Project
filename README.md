# Study Bot

A RAG study tutor. It answers questions using study material you upload, in
three tutoring modes (Direct, Hint based, Socratic), grounded strictly in your
material and always citing its sources. A React frontend talks to a FastAPI
backend that does the retrieval and answer generation.

## One command to run everything

From this folder:

```bash
npm install
npm run dev
```

This starts the backend and the frontend together and opens the app at
http://localhost:5173. Frontend calls to `/api` are proxied to the backend on
port 8000, so there is nothing else to configure.

### First time setup

The backend needs its Python environment and a Gemini API key before
`npm run dev` will work. From the `backend/` folder, once:

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
copy .env.example .env
```

Then open `backend/.env` and set `GEMINI_API_KEY` to your key (get one from
https://aistudio.google.com/apikey). See [backend/README.md](backend/README.md)
for more detail.

Notes:
- The first question or upload downloads the BGE-M3 embedding model (about
  2 GB). It loads in the background at startup, so a freshly uploaded document
  may sit on "indexing" for a few minutes the first time. After that it is
  cached and fast.
- `npm run dev:frontend` runs Vite on its own, but API calls will fail without
  the backend.

## Tests, linting and evaluation

```bash
# Backend: 113 tests, hermetic (no network, no Gemini key, no model download)
cd backend && pytest
cd backend && ruff check app/ tests/ eval/

# Frontend
npm run lint
npm run format:check
npm run build

# Evaluation: retrieval quality, refusal threshold sweep, faithfulness
cd backend && python -m eval.run --corpus data/uploads/<your-deck>.pptx
```

Both suites run on every push via [.github/workflows/ci.yml](.github/workflows/ci.yml).

The evaluation harness is what sets `MIN_SIMILARITY`, the threshold below which
the tutor refuses to answer rather than guess. It is derived from a gold set of
26 answerable and 10 out-of-scope questions, not picked by hand — see
[backend/eval/README.md](backend/eval/README.md).

## Layout

Three panels fill the viewport:

- Left, chat history and a New chat button.
- Centre, the active conversation with a message input and a per message
  approach picker (Direct, Hint based, Socratic).
- Right, study material with an upload area and a document list showing each
  file move from indexing to ready.

Below 1000px the side panels collapse into drawers, toggled from the bar at the
top.

## How the frontend talks to the backend

All API logic lives in one place, [src/api/studyBot.js](src/api/studyBot.js).
Each function calls a FastAPI route through the Vite proxy:

| Function | Route |
| --- | --- |
| `getConversations()` | `GET /api/conversations` |
| `getMessages(id)` | `GET /api/conversations/{id}` |
| `createConversation()` | `POST /api/conversations` |
| `sendMessage(...)` | `POST /api/chat` |
| `getDocuments()` | `GET /api/documents` |
| `uploadDocument(...)` | `POST /api/documents` then poll `GET /api/documents/{id}` |
| `deleteDocument(id)` | `DELETE /api/documents/{id}` |

The module also maps backend shapes to what the UI expects, for example
`filename` to `name` and source objects to short chip labels.
