from types import SimpleNamespace

import numpy as np
import pytest

import src.config as config
from src.embedding_store import EmbeddingStore
from src.rag_pipeline import RagPipeline


def test_embedding_store_retrieves_chunk_and_document_metadata(monkeypatch):
    class FakeEmbeddingModel:
        def encode(self, texts, **_kwargs):
            vectors = np.zeros((len(texts), 384), dtype=np.float32)
            vectors[:, 0] = 1.0
            return vectors

    monkeypatch.setattr(config, "get_embedding_model", FakeEmbeddingModel)
    store = EmbeddingStore(dimension=384)

    added = store.add_documents(
        [{
            "content": "Company headquarters are in Paris.",
            "metadata": {"file_path": "documents/company.txt", "page": 1},
        }],
        chunk_size=100,
        chunk_overlap=10,
    )
    results = store.search("Where is headquarters?", k=1)

    assert added == 1
    assert results[0].content == "Company headquarters are in Paris."
    assert results[0].metadata["file_path"] == "documents/company.txt"
    assert results[0].metadata["page"] == 1
    assert results[0].distance == pytest.approx(0.0)


def test_add_documents_can_clear_lazily_created_store(monkeypatch):
    class FakeStore:
        def __init__(self, **_kwargs):
            self.cleared = False

        def clear(self):
            self.cleared = True

        def add_documents(self, documents, **_kwargs):
            assert self.cleared
            return len(documents)

    monkeypatch.setattr("src.embedding_store.EmbeddingStore", FakeStore)

    pipeline = RagPipeline()

    assert pipeline.add_documents([], replace_existing=True) == 0
    assert pipeline.embedding_store.cleared


def test_generation_uses_local_backend_and_supplies_page_citation(monkeypatch):
    captured = {}

    class FakeClient:
        def chat(self, *, think=None, **kwargs):
            captured.update(kwargs)
            captured["think"] = think
            return SimpleNamespace(
                message=SimpleNamespace(content="Headquarters are in Paris (company.pdf:page 2).")
            )

    monkeypatch.setattr(
        config,
        "get_llm",
        lambda: {
            "client": FakeClient(),
            "model": "llama3.1",
            "provider": "ollama",
        },
    )

    result = RagPipeline().generate_response(
        "Where are the headquarters?",
        [{
            "content": "The headquarters are in Paris.",
            "metadata": {"file_path": "company.pdf", "page": 2},
        }],
    )

    assert result["model_used"] == "ollama/llama3.1"
    assert "(company.pdf:page 2)" in captured["messages"][1]["content"]
    assert captured["think"] is False


def test_generation_without_documents_answers_from_general_knowledge(monkeypatch):
    captured = {}

    class FakeClient:
        def chat(self, **kwargs):
            captured.update(kwargs)
            return SimpleNamespace(message=SimpleNamespace(content="A general answer."))

    monkeypatch.setattr(
        config,
        "get_llm",
        lambda: {
            "client": FakeClient(),
            "model": "llama3.1",
            "provider": "ollama",
        },
    )

    result = RagPipeline().generate_response("What is a resume?", [])

    assert result["response"] == "A general answer."
    assert result["citations"] == []
    assert "No documents were found" in captured["messages"][1]["content"]


def test_ollama_failure_never_uses_openai(monkeypatch):
    class OfflineOllamaClient:
        def __init__(self, host):
            self.host = host

        def list(self):
            raise OSError("Ollama is offline")

    def unexpected_openai_client(**_kwargs):
        pytest.fail("OpenAI must not be used as an Ollama fallback")

    monkeypatch.setenv("LLM_PROVIDER", "ollama")
    monkeypatch.setenv("OPENAI_API_KEY", "configured-but-not-opted-in")
    monkeypatch.setattr(config.ollama, "Client", OfflineOllamaClient)
    monkeypatch.setattr(config, "OpenAI", unexpected_openai_client)

    with pytest.raises(ConnectionError, match="Failed to connect to Ollama"):
        config.get_llm()
