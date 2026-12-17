import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from httpx import Request
from fastapi import HTTPException
from fastapi.testclient import TestClient
from openai import APIError

from api import routes
from api.main import app
from src.knowledge_sources import wikipedia_attribution_metadata


client = TestClient(app)


@pytest.fixture(autouse=True)
def online_test_mode(monkeypatch):
    monkeypatch.setenv("OFFLINE", "false")
    monkeypatch.setattr(
        routes,
        "get_embedding_model_identity",
        lambda: "test/model@revision",
    )


def test_homepage_serves_lightweight_ui():
    response = client.get("/")

    assert response.status_code == 200
    assert "text/html" in response.headers["content-type"]
    assert "Qasqata - Intelligent Document Search" in response.text
    assert '<select id="docs-path" name="docs_path"' in response.text
    assert '<select id="upload-directory" name="directory"' in response.text
    assert 'id="query-duration"' in response.text
    assert 'setInterval(' in response.text
    assert 'requestJson("/query"' in response.text
    assert 'requestJson("/upload"' in response.text
    assert 'requestJson("/collect"' in response.text
    assert 'source.article_title' in response.text
    assert 'source.source_url' in response.text
    assert 'id="allow-external-research" type="checkbox"' in response.text
    assert 'id="external-research-details" hidden' in response.text
    assert "Allow Wikipedia and other approved public sources" in response.text
    assert 'id="allow-model-knowledge" type="checkbox">' in response.text
    assert "allow_model_knowledge: modelKnowledgeEnabled" in response.text
    assert 'id="allow-model-knowledge" type="checkbox" checked' not in response.text
    assert "if no source text is found" in response.text
    assert "Off by default. External-source answers use cited evidence." in response.text
    assert "NASA NTRS" not in response.text
    assert (
        "externalResearchDetails.hidden = !externalResearchToggle.checked;"
        in response.text
    )
    assert "Wikipedia text is generally under CC BY-SA 4.0" in response.text
    assert 'value="wikipedia"' in response.text
    assert "CC BY-SA 4.0 attribution and revision history" in response.text
    assert "Sources" in response.text
    assert 'id="provenance-notice"' in response.text
    assert 'value="wikidata" checked' in response.text
    assert 'value="wikipedia" checked' in response.text
    assert "Wikipedia is selected by default" in response.text
    assert 'value="nasa_ntrs"' not in response.text
    assert "Selected sources are mixed as evenly as available" in response.text
    assert (
        'placeholder="photosynthesis, Roman Empire, nuclear fusion"'
        in response.text
    )
    assert "CC0 applies to metadata, not necessarily this work" in response.text
    assert "Work-text license reported by OpenAlex" in response.text
    assert "linked work text was not fetched or used as answer evidence" in response.text
    assert 'addEventListener("change"' in response.text
    assert "one short query-rewrite call" in response.text
    assert "Query failed: " in response.text
    assert "typeof detail.error === \"string\"" in response.text
    assert "additional API charge" in response.text
    assert 'id="collect-dry-run" type="checkbox" checked' in response.text


def test_lists_existing_document_folders_under_documents_root(monkeypatch, tmp_path):
    documents_root = tmp_path / "documents"
    (documents_root / "company_name").mkdir(parents=True)
    (documents_root / "general_knowledge" / "astronomy").mkdir(parents=True)
    (tmp_path / "outside").mkdir()
    monkeypatch.setattr(routes, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(routes, "DOCUMENTS_ROOT", documents_root)

    response = client.get("/folders")

    assert response.status_code == 200
    assert response.json()["folders"] == [
        "documents",
        "documents/company_name",
        "documents/general_knowledge",
        "documents/general_knowledge/astronomy",
    ]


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
                "response": "The company is based in Paris.",
                "model_used": "ollama/llama3.1",
                "citations": ["(company.pdf:page 2)"],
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
    monkeypatch.setattr(routes, "health", lambda: {"status": "healthy"})

    response = client.post("/query", json={"question": "Where is the company based?"})

    assert response.status_code == 200
    assert response.json()["answer"].startswith("The company is based")
    assert response.json()["answer_with_sources"].endswith(
        "Sources:\n- (company.pdf:page 2)"
    )
    assert response.json()["answer"] == "The company is based in Paris."
    assert response.json()["model_knowledge_used"] is False
    assert isinstance(response.json()["elapsed_ms"], int)
    assert response.json()["elapsed_ms"] >= 0
    assert "No external sources were searched or fetched" in response.json()["provenance_notice"]
    assert "retrieved local documents" in response.json()["provenance_notice"]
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


def test_query_can_request_ephemeral_public_research(monkeypatch, tmp_path):
    calls = []

    class FakePipeline:
        def process_query(
            self,
            question,
            k,
            allow_external_research=False,
            allow_model_knowledge=False,
        ):
            calls.append((question, k, allow_external_research, allow_model_knowledge))
            return {
                "response": "A sourced response.",
                "model_used": "ollama/llama3.1",
                "context_chunks": [],
                "research_sources": [{
                    "content": "Wikidata fact.",
                    "metadata": {
                        "source": "Wikidata structured data",
                        "article_title": "Example entity",
                        "source_url": "https://www.wikidata.org/wiki/Q123",
                        "source_license": "CC0-1.0",
                        "license_url": "https://www.wikidata.org/wiki/Wikidata:Copyright",
                        "rights_scope": "Wikidata structured data",
                        "source_id": "Q123",
                    },
                }, {
                    "content": "Wikipedia excerpt.",
                    "metadata": {
                        "source": "Wikipedia",
                        "article_title": "Example article",
                        "source_url": "https://en.wikipedia.org/wiki/Example",
                        "source_license": (
                            "CC BY-SA 4.0 (default Wikipedia text license; "
                            "check page-specific notices)"
                        ),
                        "license_url": "https://creativecommons.org/licenses/by-sa/4.0/",
                        "attribution_text": "Example article on Wikipedia; see contributor history.",
                        "source_history_url": (
                            "https://en.wikipedia.org/w/index.php?"
                            "title=Example&action=history"
                        ),
                        "source_revision_url": (
                            "https://en.wikipedia.org/w/index.php?oldid=456"
                        ),
                        "source_revision_id": 456,
                        "source_revision_timestamp": "2026-11-23T12:00:00Z",
                        "content_change_notice": "Excerpted; generated answer may adapt it.",
                        "source_id": "wikipedia:123:456",
                    },
                }],
                "research_warnings": [],
                "research_attempted": True,
                "research_candidates": [{
                    "source": "OpenAlex metadata (CC0)",
                    "article_title": "Candidate paper",
                    "source_url": "https://doi.org/10.0000/example",
                    "work_license": "unknown",
                }],
            }

    monkeypatch.setattr(routes, "_resolve_docs_path", lambda _: tmp_path)
    monkeypatch.setattr(routes, "_load_pipeline", lambda _: FakePipeline())
    monkeypatch.setattr(routes, "health", lambda: {"status": "healthy"})

    response = client.post(
        "/query",
        json={
            "question": "What is this entity?",
            "allow_external_research": True,
        },
    )

    assert response.status_code == 200
    assert calls == [("What is this entity?", 5, True, False)]
    assert response.json()["external_research_attempted"] is True
    assert response.json()["external_research_used"] is True
    assert response.json()["research_candidates"][0]["work_license"] == "unknown"
    assert "uses approved external source text" in response.json()["provenance_notice"]
    assert "share-alike terms may apply" in response.json()["provenance_notice"]
    assert response.json()["sources"] == [{
        "reference_type": "external_research",
        "source": "Wikidata structured data",
        "article_title": "Example entity",
        "source_url": "https://www.wikidata.org/wiki/Q123",
        "source_license": "CC0-1.0",
        "license_url": "https://www.wikidata.org/wiki/Wikidata:Copyright",
        "rights_scope": "Wikidata structured data",
        "source_id": "Q123",
        "page": None,
        "similarity_score": None,
    }, {
        "reference_type": "external_research",
        "source": "Wikipedia",
        "article_title": "Example article",
        "source_url": "https://en.wikipedia.org/wiki/Example",
        "source_license": (
            "CC BY-SA 4.0 (default Wikipedia text license; "
            "check page-specific notices)"
        ),
        "license_url": "https://creativecommons.org/licenses/by-sa/4.0/",
        "attribution_text": "Example article on Wikipedia; see contributor history.",
        "source_history_url": "https://en.wikipedia.org/w/index.php?title=Example&action=history",
        "source_revision_url": "https://en.wikipedia.org/w/index.php?oldid=456",
        "source_revision_id": 456,
        "source_revision_timestamp": "2026-11-23T12:00:00Z",
        "content_change_notice": "Excerpted; generated answer may adapt it.",
        "source_id": "wikipedia:123:456",
        "page": None,
        "similarity_score": None,
    }]


def test_query_rejects_external_research_in_offline_mode(monkeypatch, tmp_path):
    monkeypatch.setenv("OFFLINE", "true")
    monkeypatch.setattr(routes, "_resolve_docs_path", lambda _: tmp_path)
    monkeypatch.setattr(
        routes,
        "health",
        lambda: pytest.fail("health must not run before offline rejection"),
    )

    response = client.post(
        "/query",
        json={
            "question": "A question",
            "allow_external_research": True,
        },
    )

    assert response.status_code == 409
    assert "offline mode" in response.json()["detail"].lower()


def test_query_fails_fast_when_model_is_unavailable(monkeypatch, tmp_path):
    def pipeline_must_not_load(_directory):
        pytest.fail("document indexing should not begin when the model is offline")

    monkeypatch.setattr(routes, "_resolve_docs_path", lambda _: tmp_path)
    monkeypatch.setattr(
        routes,
        "get_llm",
        lambda **_kwargs: (_ for _ in ()).throw(
            ConnectionError("Failed to connect to Ollama")
        ),
    )
    monkeypatch.setattr(routes, "_load_pipeline", pipeline_must_not_load)

    response = client.post("/query", json={"question": "A test query"})

    assert response.status_code == 503
    assert response.json()["detail"]["status"] == "unhealthy"
    assert response.json()["detail"]["provider"] == "ollama"
    assert "Failed to connect to Ollama" in response.json()["detail"]["error"]


def test_query_maps_openai_api_errors_to_bad_gateway(monkeypatch, tmp_path):
    class FailingPipeline:
        def process_query(self, *_args, **_kwargs):
            raise APIError(
                "provider rejected the request",
                request=Request("POST", "https://api.openai.com/v1/chat/completions"),
                body=None,
            )

    monkeypatch.setattr(routes, "_resolve_docs_path", lambda _: tmp_path)
    monkeypatch.setattr(routes, "health", lambda: None)
    monkeypatch.setattr(routes, "_load_pipeline", lambda _directory: FailingPipeline())

    response = client.post("/query", json={"question": "A test query"})

    assert response.status_code == 502
    assert "provider" in response.json()["detail"].lower()


def test_collection_api_defaults_to_wikidata_and_wikipedia():
    request = routes.CollectionRequest(topics=["photosynthesis"])

    assert request.sources == ["wikidata", "wikipedia"]
    assert request.dry_run is True


def test_query_model_knowledge_is_disabled_by_default():
    request = routes.QueryRequest(question="What is photosynthesis?")

    assert request.allow_model_knowledge is False


def test_query_can_explicitly_allow_model_knowledge_fallback(monkeypatch, tmp_path):
    calls = []

    class FakePipeline:
        def process_query(
            self,
            question,
            k,
            allow_model_knowledge=False,
        ):
            calls.append((question, k, allow_model_knowledge))
            return {
                "response": "Model-only answer (not source-verified): 4.",
                "model_used": "ollama/llama3.1",
                "context_chunks": [],
                "research_sources": [],
                "research_candidates": [],
                "research_attempted": False,
                "model_knowledge_used": True,
            }

    monkeypatch.setattr(routes, "_resolve_docs_path", lambda _: tmp_path)
    monkeypatch.setattr(routes, "_load_pipeline", lambda _: FakePipeline())
    monkeypatch.setattr(routes, "health", lambda: {"status": "healthy"})

    response = client.post(
        "/query",
        json={
            "question": "What is 2 + 2?",
            "allow_model_knowledge": True,
        },
    )

    assert response.status_code == 200
    assert calls == [("What is 2 + 2?", 5, True)]
    assert response.json()["model_knowledge_used"] is True
    assert response.json()["sources"] == []
    assert "general knowledge" in response.json()["provenance_notice"]
    assert "not source-verified" in response.json()["provenance_notice"]


def test_general_knowledge_index_excludes_uncleared_legacy_sources(monkeypatch, tmp_path):
    documents_root = tmp_path / "documents"
    directory = documents_root / "general_knowledge" / "example"
    directory.mkdir(parents=True)
    legacy_file = directory / "legacy.md"
    legacy_file.write_text("Legacy text", encoding="utf-8")
    added_documents = []

    class FakePipeline:
        def add_documents(self, documents, replace_existing):
            added_documents.extend(documents)

    monkeypatch.setattr(routes, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(routes, "DOCUMENTS_ROOT", documents_root)
    monkeypatch.setattr(routes, "_pipeline_cache", {})
    monkeypatch.setattr(
        routes,
        "parse_document",
        lambda _path: SimpleNamespace(
            content="Legacy text",
            metadata={
                "source": "Wikipedia API",
                "collection_method": "api_fetch",
            },
        ),
    )
    monkeypatch.setattr(routes, "RagPipeline", FakePipeline)

    pipeline = routes._load_pipeline(documents_root)

    assert added_documents == []
    assert pipeline.source_warnings
    assert "outside the configured policy" in pipeline.source_warnings[0]


def test_load_pipeline_reuses_persisted_knowledge_cache(monkeypatch, tmp_path):
    documents_root = tmp_path / "documents"
    documents_root.mkdir()
    (documents_root / "notes.txt").write_text("Local notes.", encoding="utf-8")

    class FakeCache:
        def __init__(self, _cache_root):
            pass

        def load(self, *_args, **_kwargs):
            return SimpleNamespace(
                vectors=np.asarray([[1.0, 0.0]], dtype=np.float32),
                texts=["Local notes."],
                metadata=[{"file_path": "documents/notes.txt"}],
                source_warnings=["cached warning"],
            )

    monkeypatch.setattr(routes, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(routes, "DOCUMENTS_ROOT", documents_root)
    monkeypatch.setattr(routes, "KnowledgeCache", FakeCache)
    monkeypatch.setattr(routes, "_pipeline_cache", {})
    monkeypatch.setattr(
        routes,
        "parse_document",
        lambda _path: pytest.fail("cached pipeline must not parse documents"),
    )

    pipeline = routes._load_pipeline(documents_root)

    assert pipeline.embedding_store.store_size == 1
    assert pipeline.source_warnings == ["cached warning"]


def test_load_pipeline_continues_when_cache_write_fails(
    monkeypatch,
    tmp_path,
    caplog,
):
    documents_root = tmp_path / "documents"
    documents_root.mkdir()
    (documents_root / "notes.txt").write_text("Local notes.", encoding="utf-8")

    class FakeStore:
        def export_cached_data(self):
            return (
                np.asarray([[1.0, 0.0]], dtype=np.float32),
                ["Local notes."],
                [{"file_path": "documents/notes.txt"}],
            )

    class FakePipeline:
        embedding_store = FakeStore()
        source_warnings = []

        def add_documents(self, _documents, replace_existing):
            assert replace_existing is True

    class FakeCache:
        def __init__(self, _cache_root):
            pass

        def load(self, *_args, **_kwargs):
            return None

        def save(self, *_args, **_kwargs):
            raise OSError("cache is read-only")

    monkeypatch.setattr(routes, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(routes, "DOCUMENTS_ROOT", documents_root)
    monkeypatch.setattr(routes, "KnowledgeCache", FakeCache)
    monkeypatch.setattr(routes, "RagPipeline", FakePipeline)
    monkeypatch.setattr(routes, "_pipeline_cache", {})
    monkeypatch.setattr(
        routes,
        "parse_document",
        lambda _path: SimpleNamespace(
            content="Local notes.",
            metadata={"filename": "notes.txt"},
        ),
    )

    pipeline = routes._load_pipeline(documents_root)

    assert isinstance(pipeline, FakePipeline)
    assert "Could not persist knowledge cache" in caplog.text


def test_general_knowledge_index_accepts_and_attributes_legacy_wikipedia_files(
    monkeypatch, tmp_path
):
    documents_root = tmp_path / "documents"
    directory = documents_root / "general_knowledge" / "stellar_evolution"
    directory.mkdir(parents=True)
    wikipedia_file = directory / "article.md"
    wikipedia_file.write_text("Legacy article text.", encoding="utf-8")
    added_documents = []

    class FakePipeline:
        def add_documents(self, documents, replace_existing):
            added_documents.extend(documents)

    monkeypatch.setattr(routes, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(routes, "DOCUMENTS_ROOT", documents_root)
    monkeypatch.setattr(routes, "_pipeline_cache", {})
    monkeypatch.setattr(
        routes,
        "parse_document",
        lambda _path: SimpleNamespace(
            content="Legacy article text.",
            metadata={
                "source": "Wikipedia API",
                "collection_method": "api_fetch",
                "source_url": "https://en.wikipedia.org/wiki/Stellar_evolution",
                "article_title": "Stellar evolution",
            },
        ),
    )
    monkeypatch.setattr(routes, "RagPipeline", FakePipeline)

    pipeline = routes._load_pipeline(documents_root)

    assert len(added_documents) == 1
    metadata = added_documents[0]["metadata"]
    assert metadata["source"] == "Wikipedia"
    assert metadata["source_license"].startswith("CC BY-SA 4.0")
    assert metadata["license_url"] == "https://creativecommons.org/licenses/by-sa/4.0/"
    assert "action=history" in metadata["source_history_url"]
    assert "exact Wikipedia revision was not recorded" in metadata["content_change_notice"]
    assert pipeline.source_warnings == []


def test_general_knowledge_policy_accepts_only_registered_sources():
    assert routes.is_policy_eligible_general_knowledge({
        "source": "Wikidata structured data",
        "collection_method": "wikidata_api",
        "source_license": "CC0-1.0",
        "license_url": "https://www.wikidata.org/wiki/Wikidata:Copyright",
    })
    assert routes.is_policy_eligible_general_knowledge({
        "source": "NASA Technical Reports Server",
        "collection_method": "nasa_ntrs_api",
        "source_license": "U.S. Government work; public domain in the United States",
        "license_url": "https://sti.nasa.gov/disclaimers/",
        "rights_scope": "United States",
        "rights_evidence": "Government ownership, no third-party material.",
    })
    assert not routes.is_policy_eligible_general_knowledge({
        "source": "Wikipedia API",
        "collection_method": "api_fetch",
        "source_license": "CC BY-SA",
    })
    wiki_metadata = wikipedia_attribution_metadata(
        "Example article",
        revision_id=456,
        revision_timestamp="2026-11-23T12:00:00Z",
    )
    wiki_metadata.update({
        "article_title": "Example article",
        "source_url": "https://en.wikipedia.org/wiki/Example",
        "collection_method": "wikipedia_api",
    })
    assert routes.is_policy_eligible_general_knowledge(wiki_metadata)
    assert not routes.is_policy_eligible_general_knowledge({
        **wiki_metadata,
        "source_revision_id": None,
    })
    assert routes.is_policy_eligible_general_knowledge({
        "source": "Wikipedia API",
        "collection_method": "api_fetch",
        "source_url": "https://en.wikipedia.org/wiki/Stellar_evolution",
    })


def test_provenance_notice_discloses_that_general_knowledge_is_not_answer_evidence():
    notice = routes._provenance_notice({
        "context_chunks": [],
        "research_sources": [],
        "research_candidates": [],
        "research_attempted": False,
    })

    assert "No external sources were searched or fetched" in notice
    assert "No local passages were retrieved" in notice
    assert "will not use model general knowledge as answer evidence" in notice


def test_provenance_notice_distinguishes_irrelevant_local_matches():
    notice = routes._provenance_notice({
        "context_chunks": [],
        "research_sources": [],
        "research_candidates": [],
        "research_attempted": False,
        "retrieval_metadata": {"num_retrieved_chunks": 5},
    })

    assert "No relevant local passages were found" in notice


def test_provenance_notice_reports_retrieved_local_evidence():
    notice = routes._provenance_notice({
        "context_chunks": [{
            "metadata": {"file_path": "documents/company.pdf"},
        }],
        "research_sources": [],
        "research_candidates": [],
        "research_attempted": False,
    })

    assert "answer is grounded in retrieved local documents" in notice


def test_provenance_notice_discloses_model_knowledge_answer():
    notice = routes._provenance_notice({
        "context_chunks": [],
        "research_sources": [],
        "research_candidates": [],
        "research_attempted": True,
        "model_knowledge_used": True,
    })

    assert "general knowledge" in notice
    assert "not source-verified" in notice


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
            "sources": ["wikidata", "wikipedia"],
            "dry_run": True,
        },
    )

    assert response.status_code == 200
    assert response.json()["total_documents"] == 4
    assert calls[0]["sources"] == ["wikidata", "wikipedia"]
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


def test_collect_endpoint_rejects_network_collection_in_offline_mode(monkeypatch):
    monkeypatch.setenv("OFFLINE", "true")
    monkeypatch.setattr(
        routes,
        "Fetcher",
        lambda: pytest.fail("offline collection must not create a fetcher"),
    )

    response = client.post(
        "/collect",
        json={"topics": ["stellar evolution"], "dry_run": True},
    )

    assert response.status_code == 409
    assert "offline mode" in response.json()["detail"].lower()


def test_collect_endpoint_rejects_blank_topics_and_empty_sources():
    blank_topic = client.post("/collect", json={"topics": ["  "]})
    empty_sources = client.post("/collect", json={"topics": ["python"], "sources": []})

    assert blank_topic.status_code == 422
    assert empty_sources.status_code == 422
