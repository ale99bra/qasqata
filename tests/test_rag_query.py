import json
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
        [
            {
                "content": "The headquarters are in Paris.",
                "metadata": {"file_path": "company.pdf", "page": 2},
            },
            {
                "content": "Stars change during their lifetimes.",
                "metadata": {
                    "source": "Wikipedia",
                    "article_title": "Stellar evolution",
                    "source_url": "https://en.wikipedia.org/wiki/Stellar_evolution",
                    "source_license": (
                        "CC BY-SA 4.0 (default Wikipedia text license; "
                        "check page-specific notices)"
                    ),
                    "source_history_url": (
                        "https://en.wikipedia.org/w/index.php?"
                        "title=Stellar_evolution&action=history"
                    ),
                },
            },
        ],
    )

    assert result["model_used"] == "ollama/llama3.1"
    assert "(company.pdf:page 2)" in captured["messages"][1]["content"]
    assert "CC BY-SA 4.0 (default Wikipedia text license" in captured["messages"][1]["content"]
    assert "title=Stellar_evolution&action=history" in captured["messages"][1]["content"]
    assert "only factual evidence" in captured["messages"][1]["content"]
    assert "If the passages support only part" in captured["messages"][1]["content"]
    assert captured["think"] is False


def test_generation_without_sources_abstains_without_calling_the_llm(monkeypatch):
    monkeypatch.setattr(
        config,
        "get_llm",
        lambda: pytest.fail("the LLM must not be called without evidence"),
    )

    result = RagPipeline().generate_response("What is a resume?", [])

    assert "I couldn't support an answer" in result["response"]
    assert "I won't guess" in result["response"]
    assert result["citations"] == []
    assert result["model_used"] is None


def test_generation_without_citable_evidence_abstains_without_calling_the_llm(monkeypatch):
    monkeypatch.setattr(
        config,
        "get_llm",
        lambda: pytest.fail("the LLM must not be called without a reference"),
    )

    result = RagPipeline().generate_response(
        "What does this say?",
        [
            {"content": "Text with no source metadata.", "metadata": {}},
            {
                "content": " ",
                "metadata": {"file_path": "empty.pdf", "page": 1},
            },
        ],
    )

    assert "I couldn't support an answer" in result["response"]
    assert result["citations"] == []
    assert result["model_used"] is None


def test_external_research_runs_only_when_model_requests_it(monkeypatch):
    chat_calls = []
    search_calls = []

    class FakeClient:
        def chat(self, **kwargs):
            chat_calls.append(kwargs)
            if kwargs.get("format") == "json":
                content = json.dumps({
                    "needs_research": True,
                    "search_query": "stellar evolution",
                })
            else:
                content = "Stellar evolution changes over time (Wikidata Q123)."
            return SimpleNamespace(message=SimpleNamespace(content=content))

    monkeypatch.setattr(
        config,
        "get_llm",
        lambda: {
            "client": FakeClient(),
            "model": "llama3.1",
            "provider": "ollama",
        },
    )
    monkeypatch.setattr(
        RagPipeline,
        "retrieve",
        lambda *_args, **_kwargs: [{
            "content": "This local passage is incomplete.",
            "distance": 1.0,
            "metadata": {"file_path": "documents/local.md"},
        }],
    )

    def fake_search(query, _fetcher):
        search_calls.append(query)
        return {
            "documents": [{
                "content": "Stellar evolution changes over time.",
                "metadata": {
                    "source": "Wikidata structured data",
                    "article_title": "Stellar evolution",
                    "source_url": "https://www.wikidata.org/wiki/Q123",
                    "source_license": "CC0-1.0",
                },
            }],
            "candidates": [{
                "source": "OpenAlex metadata (CC0)",
                "article_title": "Metadata-only candidate",
                "source_url": "https://doi.org/10.0000/example",
                "work_license": "unknown",
            }],
            "warnings": [],
        }

    monkeypatch.setattr("src.knowledge_sources.search_public_sources", fake_search)

    result = RagPipeline().process_query(
        "How do stars evolve?",
        allow_external_research=True,
    )

    assert search_calls == ["stellar evolution"]
    assert len(chat_calls) == 2
    assert result["research_sources"][0]["metadata"]["source"] == "Wikidata structured data"
    assert result["research_candidates"][0]["article_title"] == "Metadata-only candidate"
    assert "https://www.wikidata.org/wiki/Q123" in chat_calls[1]["messages"][1]["content"]
    assert "Metadata-only candidate" not in chat_calls[1]["messages"][1]["content"]
    assert result["retrieval_metadata"]["num_research_sources"] == 1


def test_external_research_is_not_called_when_local_evidence_suffices(monkeypatch):
    class FakeClient:
        def chat(self, **kwargs):
            if kwargs.get("format") == "json":
                content = json.dumps({"needs_research": False, "search_query": ""})
            else:
                content = "The local documents answer the question."
            return SimpleNamespace(message=SimpleNamespace(content=content))

    monkeypatch.setattr(
        config,
        "get_llm",
        lambda: {
            "client": FakeClient(),
            "model": "llama3.1",
            "provider": "ollama",
        },
    )
    monkeypatch.setattr(
        RagPipeline,
        "retrieve",
        lambda *_args, **_kwargs: [{
            "content": "The local documents directly answer the question.",
            "distance": 0.3,
            "metadata": {"file_path": "documents/local.md"},
        }],
    )
    monkeypatch.setattr(
        "src.knowledge_sources.search_public_sources",
        lambda *_args, **_kwargs: pytest.fail("research was not requested"),
    )

    result = RagPipeline().process_query(
        "A question answered by local documents",
        allow_external_research=True,
    )

    assert result["research_sources"] == []
    assert result["research_warnings"] == []
    assert len(result["context_chunks"]) == 1


def test_weak_local_match_forces_research_and_is_not_answer_context(monkeypatch):
    captured = {}
    search_calls = []

    class FakeClient:
        def chat(self, **kwargs):
            captured.update(kwargs)
            return SimpleNamespace(
                message=SimpleNamespace(content="Resident Evil Requiem was released on the sourced date.")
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
    monkeypatch.setattr(
        RagPipeline,
        "retrieve",
        lambda *_args, **_kwargs: [{
            "content": "Grand Theft Auto VI is an upcoming game.",
            "distance": 1.3103,
            "metadata": {"file_path": "documents/general_knowledge/gta_6.md"},
        }],
    )
    def fake_search(query, _fetcher):
        search_calls.append(query)
        return {
            "documents": [{
                "content": "Resident Evil Requiem release date source passage.",
                "metadata": {
                    "source": "Wikipedia",
                    "article_title": "Resident Evil Requiem",
                    "source_url": "https://en.wikipedia.org/wiki/Resident_Evil_Requiem",
                    "source_license": "CC BY-SA 4.0",
                },
            }],
            "candidates": [],
            "warnings": [],
        }

    monkeypatch.setattr("src.knowledge_sources.search_public_sources", fake_search)

    pipeline = RagPipeline()
    monkeypatch.setattr(
        pipeline,
        "_research_query",
        lambda *_args, **_kwargs: pytest.fail("weak local evidence must bypass model routing"),
    )
    result = pipeline.process_query(
        "When was Resident Evil Requiem released?",
        allow_external_research=True,
    )

    assert search_calls == ["When was Resident Evil Requiem released?"]
    assert result["context_chunks"] == []
    assert result["retrieval_metadata"]["num_retrieved_chunks"] == 1
    assert "Grand Theft Auto VI" not in captured["messages"][1]["content"]
    assert "Resident Evil Requiem release date source passage." in captured["messages"][1]["content"]


def test_weak_local_match_abstains_when_external_research_is_off(monkeypatch):
    monkeypatch.setattr(
        config,
        "get_llm",
        lambda: pytest.fail("weak local evidence must not reach the LLM"),
    )
    monkeypatch.setattr(
        RagPipeline,
        "retrieve",
        lambda *_args, **_kwargs: [{
            "content": "Grand Theft Auto VI is an upcoming game.",
            "distance": 1.3103,
            "metadata": {"file_path": "documents/general_knowledge/gta_6.md"},
        }],
    )

    result = RagPipeline().process_query(
        "When was Resident Evil Requiem released?",
        allow_external_research=False,
    )

    assert result["context_chunks"] == []
    assert "I couldn't support an answer" in result["response"]
    assert result["model_used"] is None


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
