"""Integration tests for the RAG Starter Kit API."""
import pytest
from unittest.mock import patch, MagicMock
from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)

MOCK_EMBEDDING = [0.1] * 1536  # ada-002 dimension

# ── Fixtures ──────────────────────────────────────────────────────────────────

@pytest.fixture(autouse=True)
def mock_chroma(tmp_path, monkeypatch):
    """Use a temporary ChromaDB path for each test."""
    monkeypatch.setenv("CHROMA_PATH", str(tmp_path / "test_chroma"))
    # Reset the cached client between tests
    import app.services.retriever as retriever
    retriever._client = None
    yield
    retriever._client = None


@pytest.fixture
def mock_embed():
    with patch("app.services.embedder.embed", return_value=[MOCK_EMBEDDING]) as m:
        yield m


@pytest.fixture
def mock_embed_batch():
    """Returns one embedding per input text."""
    def _embed(texts):
        return [MOCK_EMBEDDING for _ in texts]
    with patch("app.services.embedder.embed", side_effect=_embed) as m:
        yield m


@pytest.fixture
def mock_llm():
    with patch("app.services.llm.stream_answer", return_value=iter(["Hello ", "world!"])) as m:
        yield m


# ── Health ────────────────────────────────────────────────────────────────────

def test_health():
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json()["status"] == "ok"


# ── Ingest ────────────────────────────────────────────────────────────────────

def test_ingest_text_success(mock_embed_batch):
    resp = client.post("/ingest/text", json={
        "text": "FastAPI is a modern Python web framework. " * 20,
        "collection": "test",
    })
    assert resp.status_code == 200
    data = resp.json()
    assert data["collection"] == "test"
    assert data["chunks_added"] >= 1


def test_ingest_text_empty():
    resp = client.post("/ingest/text", json={"text": "   ", "collection": "test"})
    assert resp.status_code == 422


def test_ingest_text_custom_chunk_size(mock_embed_batch):
    text = "word " * 1000  # 1000 words
    resp = client.post("/ingest/text", json={
        "text": text,
        "collection": "test",
        "chunk_size": 100,
        "overlap": 10,
    })
    assert resp.status_code == 200
    assert resp.json()["chunks_added"] >= 9  # ~10 chunks of 100 words


# ── Query ─────────────────────────────────────────────────────────────────────

def test_query_empty_collection():
    resp = client.post("/query", json={"question": "What is FastAPI?", "collection": "empty"})
    assert resp.status_code == 404


def test_query_non_empty_collection(mock_embed_batch, mock_llm):
    # First ingest
    client.post("/ingest/text", json={
        "text": "FastAPI is fast. " * 50,
        "collection": "test",
    })

    # Then query
    with patch("app.services.embedder.embed", return_value=[MOCK_EMBEDDING]):
        resp = client.post("/query", json={
            "question": "What is FastAPI?",
            "collection": "test",
            "stream": False,
        })
    assert resp.status_code == 200
    data = resp.json()
    assert "answer" in data
    assert "sources" in data
    assert len(data["sources"]) >= 1


def test_query_empty_question(mock_embed_batch):
    resp = client.post("/query", json={"question": "", "collection": "test"})
    assert resp.status_code == 422


# ── Collections ───────────────────────────────────────────────────────────────

def test_collection_stats_empty():
    resp = client.get("/collection/nonexistent/stats")
    assert resp.status_code == 200
    assert resp.json()["document_count"] == 0


def test_delete_collection(mock_embed_batch):
    # Ingest into a collection
    client.post("/ingest/text", json={"text": "data " * 50, "collection": "to-delete"})
    # Delete it
    resp = client.delete("/collection/to-delete")
    assert resp.status_code == 200
    assert resp.json()["deleted"] == "to-delete"


def test_delete_nonexistent_collection():
    resp = client.delete("/collection/does-not-exist")
    assert resp.status_code == 404
