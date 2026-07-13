"""Offline smoke test: exercises everything that does not need the BGE-M3
download or a live Gemini key. Run from backend/ with the venv active."""

import io
import tempfile
from pathlib import Path

# Use a throwaway data dir so the test never touches real state.
tmp = Path(tempfile.mkdtemp())
import os

os.environ["DATA_DIR"] = str(tmp)
os.environ["EAGER_LOAD_EMBEDDINGS"] = "false"
os.environ["ALLOWED_ORIGINS"] = "http://localhost:5173"

import fitz  # PyMuPDF
from fastapi.testclient import TestClient

from app.main import app
from app.services.ingestion import chunk_text, extract_pdf

client = TestClient(app)
passed = 0
failed = 0


def check(name, condition):
    global passed, failed
    if condition:
        passed += 1
        print(f"  ok   {name}")
    else:
        failed += 1
        print(f"  FAIL {name}")


print("chunk_text")
chunks = chunk_text(" ".join(str(i) for i in range(1000)), size=600, overlap=100)
check("splits long text into overlapping chunks", len(chunks) == 2)
check("first chunk has 600 words", len(chunks[0].split()) == 600)

print("extract_pdf")
pdf_path = tmp / "sample.pdf"
doc = fitz.open()
page = doc.new_page()
page.insert_text((72, 72), "Mitochondria are the powerhouse of the cell.")
doc.save(pdf_path)
doc.close()
pages = extract_pdf(str(pdf_path))
check("extracts one page with location", len(pages) == 1 and pages[0][0] == "page 1")
check("extracts the page text", "powerhouse" in pages[0][1])

print("GET /api/health")
r = client.get("/api/health")
check("health ok", r.status_code == 200 and r.json()["status"] == "ok")

print("GET /api/documents (empty)")
r = client.get("/api/documents")
check("empty list", r.status_code == 200 and r.json() == [])

print("POST /api/documents rejects non pdf/pptx")
r = client.post(
    "/api/documents",
    files={"file": ("notes.txt", io.BytesIO(b"hello"), "text/plain")},
)
check("txt rejected with 400", r.status_code == 400)
check("clear message", "PDF and PPTX" in r.json()["detail"])

print("Conversations CRUD")
r = client.post("/api/conversations")
check("create returns 201", r.status_code == 201)
conv_id = r.json()["id"]
check("has New chat title", r.json()["title"] == "New chat")
r = client.get("/api/conversations")
check("list contains it", any(c["id"] == conv_id for c in r.json()))
r = client.get(f"/api/conversations/{conv_id}")
check("detail has empty messages", r.json()["messages"] == [])
r = client.get("/api/conversations/does-not-exist")
check("missing conversation 404", r.status_code == 404)

print("POST /api/chat on empty index gives honest not-found")
r = client.post("/api/chat", json={"question": "What is a gene?", "approach": "direct"})
check("chat ok", r.status_code == 200)
body = r.json()
check("no sources", body["sources"] == [])
check("honest not-found answer", "cannot find" in body["answer"].lower())
check("returns a conversation id", bool(body["conversation_id"]))

print("Chat persisted the two messages")
r = client.get(f"/api/conversations/{body['conversation_id']}")
msgs = r.json()["messages"]
check("two messages stored", len(msgs) == 2)
check("user then bot", msgs[0]["role"] == "user" and msgs[1]["role"] == "bot")
check("title taken from question", r.json()["title"].startswith("What is a gene"))

print("Persistence across a fresh store instance")
import app.services.store as store

store._record_store = None  # force reload from disk
reloaded = store.get_record_store().get_conversation(body["conversation_id"])
check("conversation survived reload", reloaded is not None and len(reloaded["messages"]) == 2)

print(f"\n{passed} passed, {failed} failed")
raise SystemExit(1 if failed else 0)
