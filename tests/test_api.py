import subprocess
import sys
from pathlib import Path

import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient

from api import routes
from api.main import app


client = TestClient(app)


def test_homepage_serves_lightweight_ui():
    response = client.get("/")

    assert response.status_code == 200
    assert "text/html" in response.headers["content-type"]
    assert "RAG Knowledge Desk" in response.text
    assert 'requestJson("/query"' in response.text
    assert 'requestJson("/upload"' in response.text
    assert 'requestJson("/collect"' in response.text
    assert 'source.article_title' in response.text
    assert 'source.source_url' in response.text
    assert 'id="collect-dry-run" type="checkbox" checked' in response.text


def test_main_imports_when_run_from_api_directory():
    api_directory = Path(__file__).resolve().parents[1] / "api"
    subprocess.run(
        [sys.executable, "-c", "import main"],
        cwd=api_directory,
        check=True,
        capture_output=True,
        text=True,
    )


def test_query_returns_cited_sources(monkeypatch, tmp_path):
    class FakePipeline:
        def process_query(self, question, k):
            return {
                "response": "The company is based in Paris (company.pdf:page 2).",
                "model_used": "ollama/llama3.1",
                "context_chunks": [
                    {
                        "distance": 0.2,
                        "metadata": {
                            "file_path": "documents/acme/company.pdf",
                            "page": 2,
                            "source": "Wikipedia API",
                            "article_title": "Example article",
                            "source_url": "https://example.test/article",
                            "topic": "example",
                            "date_collected": "2026-11-23",
                            "collection_method": "api_fetch",
                        },
                    },
                    {
                        "distance": 0.4,
                        "metadata": {
                            "file_path": "documents/acme/company.pdf",
                            "page": 2,
                        },
                    },
                ],
            }

    monkeypatch.setattr(routes, "_resolve_docs_path", lambda _: tmp_path)
    monkeypatch.setattr(routes, "_load_pipeline", lambda _: FakePipeline())

    response = client.post("/query", json={"question": "Where is the company based?"})

    assert response.status_code == 200
    assert response.json()["answer"].startswith("The company is based")
    assert response.json()["model_used"] == "ollama/llama3.1"
    assert response.json()["sources"] == [{
        "file_path": "documents/acme/company.pdf",
        "source": "Wikipedia API",
        "article_title": "Example article",
        "source_url": "https://example.test/article",
        "topic": "example",
        "date_collected": "2026-11-23",
        "collection_method": "api_fetch",
        "page": 2,
        "similarity_score": pytest.approx(0.9),
    }]


def test_health_reports_ollama_failure_without_provider_fallback(monkeypatch):
    calls = []

    def fail_local_backend(provider, model_name):
        calls.append((provider, model_name))
        raise ConnectionError("Ollama is unavailable")

    monkeypatch.setenv("LLM_PROVIDER", "ollama")
    monkeypatch.setenv("OLLAMA_DEFAULT_MODEL", "llama3.1")
    monkeypatch.setattr(routes, "get_llm", fail_local_backend)

    with pytest.raises(HTTPException) as error:
        routes.health()

    assert error.value.status_code == 503
    assert error.value.detail["provider"] == "ollama"
    assert calls == [("ollama", "llama3.1")]


def test_upload_stores_supported_file_in_requested_subdirectory(monkeypatch, tmp_path):
    documents_root = tmp_path / "documents"
    monkeypatch.setattr(routes, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(routes, "DOCUMENTS_ROOT", documents_root)

    class FakePipeline:
        statistics = {"store_stats": {"store_size": 1}}

    monkeypatch.setattr(routes, "_load_pipeline", lambda *_args, **_kwargs: FakePipeline())

    response = client.post(
        "/upload",
        files=[("file", ("notes.txt", b"Some company notes.", "text/plain"))],
        data={"directory": "documents/acme"},
    )

    assert (documents_root / "acme" / "notes.txt").read_bytes() == b"Some company notes."
    assert response.status_code == 200
    assert response.json()["indexed_chunks"] == 1
    assert response.json()["uploaded_files"] == ["documents/acme/notes.txt"]


def test_collect_endpoint_uses_fixed_knowledge_folder_and_returns_topic_results(monkeypatch, tmp_path):
    documents_root = tmp_path / "documents"
    monkeypatch.setattr(routes, "DOCUMENTS_ROOT", documents_root)
    calls = []

    class FakeFetcher:
        pass

    def fake_collect_topic(**kwargs):
        calls.append(kwargs)
        kwargs["errors"].append("GitHub source failed for test")
        return 2

    monkeypatch.setattr(routes, "Fetcher", FakeFetcher)
    monkeypatch.setattr(routes, "collect_topic", fake_collect_topic)

    response = client.post(
        "/collect",
        json={
            "topics": ["stellar evolution", "stellar evolution", "core collapse"],
            "num_articles": 2,
            "sources": ["wikipedia"],
            "dry_run": True,
        },
    )

    assert response.status_code == 200
    assert response.json()["total_documents"] == 4
    assert [item["topic"] for item in response.json()["results"]] == [
        "stellar evolution",
        "core collapse",
    ]
    assert response.json()["dry_run"] is True
    assert response.json()["results"][0]["warnings"] == [
        "GitHub source failed for test"
    ]
    assert len(calls) == 2
    assert all(call["output_dir"] == documents_root / "general_knowledge" for call in calls)
    assert all(call["dry_run"] is True for call in calls)
    assert not documents_root.exists()


def test_collect_endpoint_rejects_blank_topics_and_empty_sources():
    blank_topic = client.post("/collect", json={"topics": ["  "]})
    empty_sources = client.post("/collect", json={"topics": ["python"], "sources": []})

    assert blank_topic.status_code == 422
    assert empty_sources.status_code == 422
