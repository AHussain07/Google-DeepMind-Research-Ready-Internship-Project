# Study Bot

A RAG study tutor. It answers questions using study material you upload, in
three tutoring modes (Direct, Hint based, Socratic), grounded strictly in your
material and always citing its sources. Answers stream in as they are written.
It also generates study material from your documents: summaries, flashcards,
FAQs, study guides and concept maps — concept maps come back as Mermaid
diagrams the app draws in the chat, and flashcards can be exported as an Anki
deck. A React frontend talks to a FastAPI backend that does the retrieval and
answer generation.

Lecture slides keep most of their content in diagrams, so ingestion reads the
pictures too: each picture-bearing slide is rendered, described, and that
description is indexed beside the slide's text — see
[backend/README.md](backend/README.md#figure-descriptions).

The tutor's behaviour rules, and how each one is enforced and measured, are in
[docs/INSTRUCTOR_MANUAL.md](docs/INSTRUCTOR_MANUAL.md). Instructors can add
their own rules without touching the code.

![The design: knowledge base construction, the tutoring engine with its three
modes, the student interface, generated study material, and the evaluation
comparing a direct-answer baseline against Socratic tutoring](Socratic%20Agent.png)

That is the plan the repo implements: panels 1 to 4 are the running app, and
panel 5 is the [evaluation suite](evaluation/).

## Repo map

| Path | What is in it |
| --- | --- |
| [src/](src/) | The React frontend: three panels, one API module |
| [backend/](backend/) | FastAPI app, ingestion, retrieval, generation — [backend/README.md](backend/README.md) |
| [evaluation/](evaluation/) | The measurement suite and its results — [evaluation/README.md](evaluation/README.md) |
| [docs/](docs/) | The instructor manual and the evaluation methodology |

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
- Figure descriptions add one model call per picture-bearing slide at upload
  time, which is more than a free-tier key's daily allowance for a whole module.
  Turn them off with `ENABLE_IMAGE_DESCRIPTIONS=false`. Documents already
  uploaded are unaffected either way until the index is rebuilt with
  `python -m scripts.reindex`.
- `npm run dev:frontend` runs Vite on its own, but API calls will fail without
  the backend.

## Tests and linting

```bash
# Backend
cd backend && ruff check app/ tests/ && pytest -q

# Evaluation suite
ruff check evaluation/
backend/.venv/Scripts/python.exe -m pytest evaluation/tests -q

# Frontend
npm run lint
npm run format:check
npm run build
```

All three run on pull requests, and on pushes to `main`, via
[.github/workflows/ci.yml](.github/workflows/ci.yml). No test needs a network:
the Gemini key is blanked so a stray call fails loudly rather than spending
quota, and the embedder is never loaded. Anything that would genuinely need
either is marked `llm` or `embeddings` and deselected in CI, so the suite stays
offline by construction.

## Refusing rather than guessing

`MIN_SIMILARITY` is the similarity floor below which the tutor says the answer
is not in your material instead of guessing at it. It was swept over a gold set
of 24 in-scope and 6 out-of-scope questions rather than picked by hand, and the
sweep is worth reading before trusting it: on that corpus the two score
distributions overlap, two thresholds tie on F1 with opposite failure modes, and
0.48 is the one that would rather answer an adjacent out-of-scope question than
wrongly refuse a real one. The full reasoning sits on the setting itself in
[backend/app/config.py](backend/app/config.py), and
[evaluation/scripts/task5_scope.py](evaluation/scripts/task5_scope.py) re-derives
it for whatever corpus is actually indexed.

## Evaluation

[evaluation/](evaluation/) measures the tutor against real indexed material
rather than a toy fixture: corpus and retrieval quality, the refusal threshold,
latency and cost, and the three-mode comparison that is the point of the
project. The corpus tasks ran against the indexed first-year computing module
(CO1101, 28 PDFs, 542 pages); the mode study ran against the Internet and Cloud
Computing deck (499 chunks, 176 of them figure descriptions). Every run records
its corpus, models and parameters in a manifest, so a number is always traceable
to what produced it.

The headline study asks which tutoring style teaches best and which answers most
accurately, and treats those as two separate questions on purpose — Direct mode
wins a single-turn accuracy comparison by construction, because Hint and
Socratic withhold the answer deliberately, so the fair accuracy comparison is a
multi-turn dialogue with a simulated student instead.

The judge runs on Claude rather than Gemini, so the tutor is not grading itself
and judging does not consume the tutor's free-tier quota — roughly 20 Flash
requests a day, which is why collecting answers and grading them are separate
commands and a run resumes across days rather than failing.

| Document | What it holds |
| --- | --- |
| [evaluation/README.md](evaluation/README.md) | How to run it, and what each task measures |
| [docs/EVALUATION_APPROACH.md](docs/EVALUATION_APPROACH.md) | The methodology and the reasoning behind it, readable on its own |
| [evaluation/MODE_STUDY.md](evaluation/MODE_STUDY.md) | The mode study protocol and the decision rule fixed before the run |
| [evaluation/results/REPORT.md](evaluation/results/REPORT.md) | The numbers, with n and caveats attached |
| [evaluation/results/FINDINGS.md](evaluation/results/FINDINGS.md) | What the mode study found, including where it is underpowered |
| [evaluation/results/CV_METRICS.md](evaluation/results/CV_METRICS.md) | Every metric rated for how well it would survive being challenged |

## Layout

Three panels fill the viewport:

- Left, chat history and a New chat button.
- Centre, the active conversation with a message input, a per message approach
  picker (Direct, Hint based, Socratic), and a Generate menu that turns any
  selection of documents into study material.
- Right, study material with an upload area and a document list showing each
  file move from indexing to ready.

Below 1000px the side panels collapse into drawers, toggled from the bar at the
top.

## How the frontend talks to the backend

All API logic lives in one place, [src/api/studyBot.js](src/api/studyBot.js).
Each function calls a FastAPI route through the Vite proxy:

| Function | Route |
| --- | --- |
| `waitForBackend()` | `GET /api/health`, polled until the backend binds its port |
| `getConversations()` | `GET /api/conversations` |
| `getMessages(id)` | `GET /api/conversations/{id}` |
| `createConversation()` | `POST /api/conversations` |
| `deleteConversation(id)` | `DELETE /api/conversations/{id}` |
| `sendMessageStream(...)` | `POST /api/chat/stream`, Server-Sent Events — what the chat actually uses |
| `sendMessage(...)` | `POST /api/chat`, the unstreamed equivalent |
| `generateMaterial(...)` | `POST /api/generate` |
| `downloadMaterial(...)` | `GET /api/generate/{id}/download?format=markdown\|pdf\|apkg` |
| `getDocuments()` | `GET /api/documents` |
| `uploadDocument(...)` | `POST /api/documents` then poll `GET /api/documents/{id}` |
| `deleteDocument(id)` | `DELETE /api/documents/{id}` |

The module also maps backend shapes to what the UI expects, for example
`filename` to `name` and source objects to short chip labels. Downloads are
fetched and saved from a blob rather than followed as a plain link, so an export
the server could not build surfaces as an error instead of silently saving the
error body as a file.
