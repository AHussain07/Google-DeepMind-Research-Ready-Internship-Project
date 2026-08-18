"""End-to-end API behaviour through FastAPI's TestClient.

No network: the index starts empty, so /api/chat takes the refusal path and
never reaches Gemini.
"""

import io
import json

from app.services import store


class TestHealth:
    def test_health_ok(self, client):
        response = client.get("/api/health")
        assert response.status_code == 200
        assert response.json()["status"] == "ok"


class TestDocuments:
    def test_list_is_empty_initially(self, client):
        assert client.get("/api/documents").json() == []

    def test_rejects_unsupported_extension(self, client):
        response = client.post(
            "/api/documents",
            files={"file": ("notes.txt", io.BytesIO(b"hello"), "text/plain")},
        )
        assert response.status_code == 400
        assert "PDF and PPTX" in response.json()["detail"]

    def test_rejects_empty_file(self, client):
        response = client.post(
            "/api/documents",
            files={"file": ("empty.pdf", io.BytesIO(b""), "application/pdf")},
        )
        assert response.status_code == 400

    def test_rejects_a_file_over_the_size_limit(self, client):
        """Without a cap the whole upload is read into memory."""
        from app.routers.documents import MAX_UPLOAD_BYTES

        oversized = b"x" * (MAX_UPLOAD_BYTES + 1)
        response = client.post(
            "/api/documents",
            files={"file": ("huge.pdf", io.BytesIO(oversized), "application/pdf")},
        )
        assert response.status_code == 413
        assert "too large" in response.json()["detail"].lower()

    def test_extension_check_is_case_insensitive(self, client):
        response = client.post(
            "/api/documents",
            files={"file": ("NOTES.PDF", io.BytesIO(b"%PDF-1.4 fake"), "application/pdf")},
        )
        assert response.status_code == 201

    def test_missing_document_is_404(self, client):
        assert client.get("/api/documents/nope").status_code == 404
        assert client.delete("/api/documents/nope").status_code == 404


class TestConversations:
    def test_create_returns_201_with_default_title(self, client):
        response = client.post("/api/conversations")
        assert response.status_code == 201
        assert response.json()["title"] == "New chat"

    def test_created_conversation_appears_in_the_list(self, client):
        conv_id = client.post("/api/conversations").json()["id"]
        listed = client.get("/api/conversations").json()
        assert any(c["id"] == conv_id for c in listed)

    def test_new_conversation_has_no_messages(self, client):
        conv_id = client.post("/api/conversations").json()["id"]
        assert client.get(f"/api/conversations/{conv_id}").json()["messages"] == []

    def test_missing_conversation_is_404(self, client):
        assert client.get("/api/conversations/does-not-exist").status_code == 404

    def test_delete_removes_it(self, client):
        conv_id = client.post("/api/conversations").json()["id"]
        assert client.delete(f"/api/conversations/{conv_id}").status_code == 204
        assert client.get(f"/api/conversations/{conv_id}").status_code == 404


class TestChat:
    def test_empty_index_gives_an_honest_refusal(self, client):
        """With nothing indexed the tutor must say so rather than answering
        from the model's own knowledge."""
        response = client.post(
            "/api/chat", json={"question": "What is a gene?", "approach": "direct"}
        )
        assert response.status_code == 200
        body = response.json()
        assert "cannot find" in body["answer"].lower()
        assert body["sources"] == []
        assert body["conversation_id"]

    def test_whitespace_only_question_is_rejected(self, client):
        # Passes Pydantic's min_length, so the router's strip() check catches it.
        assert client.post("/api/chat", json={"question": "   "}).status_code == 400

    def test_empty_question_is_rejected_by_validation(self, client):
        assert client.post("/api/chat", json={"question": ""}).status_code == 422

    def test_both_messages_are_persisted(self, client):
        conv_id = client.post(
            "/api/chat", json={"question": "What is a gene?", "approach": "direct"}
        ).json()["conversation_id"]

        messages = client.get(f"/api/conversations/{conv_id}").json()["messages"]
        assert len(messages) == 2
        assert [m["role"] for m in messages] == ["user", "bot"]

    def test_conversation_is_titled_from_the_question(self, client):
        conv_id = client.post(
            "/api/chat", json={"question": "What is a gene?", "approach": "direct"}
        ).json()["conversation_id"]
        assert client.get(f"/api/conversations/{conv_id}").json()["title"].startswith(
            "What is a gene"
        )

    def test_chat_returns_the_canonical_title(self, client):
        """The frontend adopts this rather than reimplementing the naming rule,
        so it has to match what the store actually stored."""
        body = client.post(
            "/api/chat", json={"question": "What is a gene?", "approach": "direct"}
        ).json()
        stored = client.get(f"/api/conversations/{body['conversation_id']}").json()
        assert body["title"] == stored["title"]

    def test_long_question_title_is_truncated_by_the_backend(self, client):
        body = client.post("/api/chat", json={"question": "w " * 100}).json()
        assert body["title"].endswith("…")
        assert len(body["title"]) == 41

    def test_chat_reuses_an_existing_conversation(self, client):
        conv_id = client.post("/api/conversations").json()["id"]
        response = client.post(
            "/api/chat",
            json={"question": "What is a gene?", "conversation_id": conv_id},
        )
        assert response.json()["conversation_id"] == conv_id

    def test_unknown_conversation_id_starts_a_new_one(self, client):
        response = client.post(
            "/api/chat", json={"question": "Hi?", "conversation_id": "ghost"}
        )
        assert response.status_code == 200
        assert response.json()["conversation_id"] != "ghost"

    def test_invalid_approach_is_rejected(self, client):
        response = client.post(
            "/api/chat", json={"question": "Hi?", "approach": "telepathy"}
        )
        assert response.status_code == 422


class TestChatStream:
    """The streaming endpoint. On an empty index it takes the refusal path, so
    these run without Gemini."""

    def _events(self, client, payload) -> list[dict]:
        response = client.post("/api/chat/stream", json=payload)
        assert response.status_code == 200
        assert response.headers["content-type"].startswith("text/event-stream")

        events = []
        for block in response.text.split("\n\n"):
            for line in block.split("\n"):
                if line.startswith("data: "):
                    events.append(json.loads(line[6:]))
        return events

    def test_stream_starts_with_the_conversation_id(self, client):
        """Sent before generation so the frontend can adopt the conversation
        even if the answer then fails."""
        events = self._events(client, {"question": "What is a gene?"})
        assert events[0]["type"] == "start"
        assert events[0]["conversation_id"]

    def test_stream_ends_with_a_done_event(self, client):
        events = self._events(client, {"question": "What is a gene?"})
        assert events[-1]["type"] == "done"
        assert "cannot find" in events[-1]["answer"].lower()
        assert events[-1]["sources"] == []
        assert events[-1]["title"].startswith("What is a gene")

    def test_tokens_concatenate_to_the_final_answer(self, client):
        events = self._events(client, {"question": "What is a gene?"})
        tokens = "".join(e["text"] for e in events if e["type"] == "token")
        done = events[-1]
        assert tokens.strip() == done["answer"].strip()

    def test_stream_persists_both_messages(self, client):
        """The stream must store the exchange, exactly as /api/chat does."""
        events = self._events(client, {"question": "What is a gene?"})
        conv_id = events[-1]["conversation_id"]

        messages = client.get(f"/api/conversations/{conv_id}").json()["messages"]
        assert len(messages) == 2
        assert [m["role"] for m in messages] == ["user", "bot"]

    def test_stream_reuses_an_existing_conversation(self, client):
        conv_id = client.post("/api/conversations").json()["id"]
        events = self._events(
            client, {"question": "What is a gene?", "conversation_id": conv_id}
        )
        assert events[0]["conversation_id"] == conv_id
        assert events[-1]["conversation_id"] == conv_id

    def test_blank_question_is_rejected_before_streaming(self, client):
        assert client.post("/api/chat/stream", json={"question": "   "}).status_code == 400


class TestGenerate:
    """The material types the frontend can ask for.

    None of these reach Gemini: with no documents indexed, generation fails on
    document validation first. That is enough to prove the request got past
    schema validation, which is where a material type added to prompts.py but
    forgotten in schemas.py would fail.
    """

    def test_every_material_type_is_accepted(self, client):
        for material_type in ("summary", "flashcards", "faq", "study_guide", "concept_map"):
            response = client.post(
                "/api/generate",
                json={"material_type": material_type, "document_ids": ["missing"]},
            )
            # 400 = accepted, then failed on the missing document. 422 would
            # mean the type itself was rejected.
            assert response.status_code == 400, material_type
            assert "no longer exists" in response.json()["detail"]

    def test_an_unknown_material_type_is_rejected(self, client):
        response = client.post(
            "/api/generate",
            json={"material_type": "podcast", "document_ids": ["missing"]},
        )
        assert response.status_code == 422

    def test_at_least_one_document_is_required(self, client):
        response = client.post(
            "/api/generate", json={"material_type": "concept_map", "document_ids": []}
        )
        assert response.status_code == 422

    def test_downloading_an_unknown_generation_is_404(self, client):
        assert client.get("/api/generate/nope/download").status_code == 404


class TestPersistence:
    def test_conversation_survives_a_store_reload(self, client):
        """The stores are module singletons; dropping them forces a read back
        from disk, which is what happens on a real restart."""
        conv_id = client.post(
            "/api/chat", json={"question": "What is a gene?", "approach": "direct"}
        ).json()["conversation_id"]

        store._record_store = None  # force a reload from disk
        reloaded = store.get_record_store().get_conversation(conv_id)
        assert reloaded is not None
        assert len(reloaded["messages"]) == 2
