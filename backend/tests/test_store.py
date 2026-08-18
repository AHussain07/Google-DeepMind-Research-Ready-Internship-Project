"""Vector store behaviour, exercised with synthetic normalised vectors so no
model download is needed."""

import numpy as np

from app.services.store import EMBEDDING_DIM, RecordStore, VectorStore


def unit(vec) -> np.ndarray:
    vec = np.asarray(vec, dtype="float32")
    return vec / np.linalg.norm(vec)


def basis(index: int) -> np.ndarray:
    vec = np.zeros(EMBEDDING_DIM, dtype="float32")
    vec[index] = 1.0
    return vec


def make_store(tmp_path) -> VectorStore:
    store = VectorStore(tmp_path / "faiss.index", tmp_path / "chunks.json")
    store.add(
        np.stack([unit(basis(0)), unit(basis(1)), unit(basis(2))]),
        [
            {"document_id": "doc-a", "filename": "A.pdf", "location": "page 1", "text": "alpha"},
            {"document_id": "doc-a", "filename": "A.pdf", "location": "page 2", "text": "beta"},
            {"document_id": "doc-b", "filename": "B.pptx", "location": "slide 1", "text": "gamma"},
        ],
    )
    return store


class TestVectorStore:
    def test_add_indexes_every_vector(self, tmp_path):
        assert make_store(tmp_path).index.ntotal == 3

    def test_search_ranks_the_nearest_chunk_first(self, tmp_path):
        store = make_store(tmp_path)
        results = store.search(unit(basis(0) * 0.9 + basis(1) * 0.1), top_k=2)
        assert results[0]["text"] == "alpha"

    def test_score_is_cosine_similarity(self, tmp_path):
        store = make_store(tmp_path)
        results = store.search(unit(basis(0)), top_k=1)
        assert results[0]["score"] > 0.98  # identical direction -> ~1.0

    def test_orthogonal_query_scores_near_zero(self, tmp_path):
        """Confirms inner product really is cosine here, which is what
        MIN_SIMILARITY depends on being true."""
        store = make_store(tmp_path)
        results = store.search(unit(basis(2)), top_k=3)
        alpha = next(r for r in results if r["text"] == "alpha")
        assert abs(alpha["score"]) < 0.01

    def test_top_k_is_respected(self, tmp_path):
        assert len(make_store(tmp_path).search(unit(basis(0)), top_k=2)) == 2

    def test_document_filter_excludes_other_documents(self, tmp_path):
        """Even a query pointing straight at doc-a must return only doc-b."""
        store = make_store(tmp_path)
        results = store.search(unit(basis(0)), top_k=3, document_ids=["doc-b"])
        assert len(results) == 1
        assert results[0]["document_id"] == "doc-b"

    def test_empty_store_returns_nothing(self, tmp_path):
        store = VectorStore(tmp_path / "i.index", tmp_path / "c.json")
        assert store.is_empty
        assert store.search(unit(basis(0)), top_k=5) == []

    def test_remove_document_drops_all_its_chunks(self, tmp_path):
        store = make_store(tmp_path)
        store.remove_document("doc-a")
        assert store.index.ntotal == 1
        results = store.search(unit(basis(0)), top_k=3)
        assert all(r["document_id"] == "doc-b" for r in results)

    def test_remove_unknown_document_is_a_no_op(self, tmp_path):
        store = make_store(tmp_path)
        store.remove_document("nope")
        assert store.index.ntotal == 3

    def test_index_survives_a_reload(self, tmp_path):
        make_store(tmp_path).remove_document("doc-a")
        reloaded = VectorStore(tmp_path / "faiss.index", tmp_path / "chunks.json")
        assert reloaded.index.ntotal == 1
        results = reloaded.search(unit(basis(2)), top_k=1)
        assert results[0]["text"] == "gamma"

    def test_ids_are_not_reused_after_removal(self, tmp_path):
        """Reusing a FAISS id would silently attach one document's metadata to
        another document's vector."""
        store = make_store(tmp_path)
        store.remove_document("doc-a")
        store.add(
            np.stack([unit(basis(5))]),
            [{"document_id": "doc-c", "filename": "C.pdf", "location": "page 1", "text": "delta"}],
        )
        results = store.search(unit(basis(5)), top_k=1)
        assert results[0]["text"] == "delta"
        assert results[0]["document_id"] == "doc-c"


class TestRecordStore:
    def test_conversation_is_titled_from_its_first_question(self, tmp_path):
        store = RecordStore(tmp_path / "records.json")
        conv = store.create_conversation()
        store.append_message(
            conv["id"],
            {"id": "m1", "role": "user", "text": "What is a gene?", "created_at": "now"},
        )
        assert store.get_conversation(conv["id"])["title"] == "What is a gene?"

    def test_long_title_is_truncated_with_an_ellipsis(self, tmp_path):
        store = RecordStore(tmp_path / "records.json")
        conv = store.create_conversation()
        store.append_message(
            conv["id"],
            {"id": "m1", "role": "user", "text": "w " * 100, "created_at": "now"},
        )
        title = store.get_conversation(conv["id"])["title"]
        assert title.endswith("…")
        assert len(title) == 41  # 40 characters plus the ellipsis

    def test_bot_message_does_not_retitle(self, tmp_path):
        store = RecordStore(tmp_path / "records.json")
        conv = store.create_conversation()
        store.append_message(
            conv["id"], {"id": "m1", "role": "bot", "text": "Hello", "created_at": "now"}
        )
        assert store.get_conversation(conv["id"])["title"] == "New chat"

    def test_get_conversation_returns_a_copy(self, tmp_path):
        """Callers mutating the returned dict must not corrupt the store."""
        store = RecordStore(tmp_path / "records.json")
        conv = store.create_conversation()
        got = store.get_conversation(conv["id"])
        got["messages"].append({"role": "user", "text": "injected"})
        assert store.get_conversation(conv["id"])["messages"] == []

    def test_records_survive_a_reload(self, tmp_path):
        path = tmp_path / "records.json"
        store = RecordStore(path)
        conv = store.create_conversation()
        store.append_message(
            conv["id"], {"id": "m1", "role": "user", "text": "Q?", "created_at": "now"}
        )
        reloaded = RecordStore(path)
        assert len(reloaded.get_conversation(conv["id"])["messages"]) == 1
