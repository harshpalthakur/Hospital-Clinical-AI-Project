"""
test_api.py
-----------
Integration tests for the FastAPI app.
Uses FastAPI's built-in TestClient (no real HTTP server needed).
Ollama calls are mocked so these run 100% offline.

Run:
  pytest tests/test_api.py -v
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import pytest
from unittest.mock import AsyncMock, patch, MagicMock


# --------------------------------------------------------------------------- #
#  App fixture (mock Ollama calls)                                             #
# --------------------------------------------------------------------------- #

@pytest.fixture
def client():
    """
    Create a TestClient with Ollama calls mocked out.
    This means tests run even when Ollama is not installed.
    """
    # Mock the async generate function before importing the app
    mock_generate_result = {
        "response": "This is a mocked LLM response.",
        "prompt_eval_count": 10,
        "eval_count": 8,
    }

    with patch("app.llm_client.generate", new=AsyncMock(return_value=mock_generate_result)), \
         patch("app.llm_client.ping_ollama", new=AsyncMock(return_value=True)), \
         patch("app.llm_client.list_models", new=AsyncMock(return_value=[
             {"name": "mistral:latest", "size": 4_000_000_000, "modified_at": "2024-01-01"}
         ])):

        from fastapi.testclient import TestClient
        from app.main import app
        yield TestClient(app)


# --------------------------------------------------------------------------- #
#  Health endpoint                                                             #
# --------------------------------------------------------------------------- #

class TestHealth:
    def test_health_returns_200(self, client):
        r = client.get("/api/health")
        assert r.status_code == 200

    def test_health_has_required_fields(self, client):
        data = client.get("/api/health").json()
        assert "status" in data
        assert "ollama_reachable" in data
        assert "active_model" in data
        assert "message" in data

    def test_health_status_is_valid(self, client):
        data = client.get("/api/health").json()
        assert data["status"] in ("ok", "degraded", "error")

    def test_ollama_reachable_true_when_mocked(self, client):
        data = client.get("/api/health").json()
        assert data["ollama_reachable"] is True


# --------------------------------------------------------------------------- #
#  Chat endpoint                                                               #
# --------------------------------------------------------------------------- #

class TestChat:
    def test_chat_returns_200(self, client):
        r = client.post("/api/chat", json={"message": "Hello"})
        assert r.status_code == 200

    def test_chat_response_has_fields(self, client):
        data = client.post("/api/chat", json={"message": "Hello"}).json()
        assert "response" in data
        assert "model" in data

    def test_chat_empty_message_rejected(self, client):
        r = client.post("/api/chat", json={"message": ""})
        assert r.status_code == 422   # Pydantic validation error

    def test_chat_with_system_prompt(self, client):
        r = client.post("/api/chat", json={
            "message": "What can you do?",
            "system": "You are a Python expert.",
        })
        assert r.status_code == 200

    def test_chat_custom_temperature(self, client):
        r = client.post("/api/chat", json={
            "message": "Hello",
            "temperature": 0.1,
        })
        assert r.status_code == 200

    def test_chat_invalid_temperature_rejected(self, client):
        r = client.post("/api/chat", json={
            "message": "Hello",
            "temperature": 5.0,   # > 2.0 â invalid
        })
        assert r.status_code == 422

    def test_chat_response_not_empty(self, client):
        data = client.post("/api/chat", json={"message": "Say hello."}).json()
        assert len(data["response"]) > 0


# --------------------------------------------------------------------------- #
#  Models endpoint                                                             #
# --------------------------------------------------------------------------- #

class TestModels:
    def test_models_returns_200(self, client):
        r = client.get("/api/models")
        assert r.status_code == 200

    def test_models_has_list(self, client):
        data = client.get("/api/models").json()
        assert "models" in data
        assert isinstance(data["models"], list)

    def test_models_has_active_model(self, client):
        data = client.get("/api/models").json()
        assert "active_model" in data


# --------------------------------------------------------------------------- #
#  RAG endpoints                                                               #
# --------------------------------------------------------------------------- #

class TestRAG:
    def test_ingest_text_returns_200(self, client):
        r = client.post("/api/rag/ingest", json={
            "text": "GGUF is a file format for quantized language models.",
            "source": "test_doc",
        })
        assert r.status_code == 200

    def test_ingest_increments_count(self, client):
        client.post("/api/rag/ingest", json={"text": "A" * 50, "source": "doc1"})
        r = client.post("/api/rag/ingest", json={"text": "B" * 50, "source": "doc2"})
        data = r.json()
        assert data["total_docs_in_store"] >= 2

    def test_ingest_short_text_rejected(self, client):
        r = client.post("/api/rag/ingest", json={"text": "hi", "source": "tiny"})
        assert r.status_code == 422

    def test_status_endpoint(self, client):
        r = client.get("/api/rag/status")
        assert r.status_code == 200
        data = r.json()
        assert "total_chunks" in data
        assert "sources" in data

    def test_ask_returns_200(self, client):
        # Ingest first
        client.post("/api/rag/ingest", json={
            "text": "Ollama is a tool for running LLMs locally on your machine without cloud.",
            "source": "ollama_doc",
        })
        r = client.post("/api/rag/ask", json={"question": "What is Ollama?"})
        assert r.status_code == 200

    def test_ask_response_has_fields(self, client):
        data = client.post("/api/rag/ask", json={"question": "What is GGUF?"}).json()
        assert "answer" in data
        assert "sources" in data
        assert "context_chunks_used" in data

    def test_clear_store(self, client):
        client.post("/api/rag/ingest", json={"text": "Some content here.", "source": "to_clear"})
        r = client.delete("/api/rag/clear")
        assert r.status_code == 200
        status = client.get("/api/rag/status").json()
        assert status["total_chunks"] == 0

    def test_logs_endpoint(self, client):
        r = client.get("/api/logs")
        assert r.status_code == 200
        assert "logs" in r.json()
