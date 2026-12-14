import pytest

import src.config as config
from src.rag_pipeline import RagPipeline


def test_offline_mode_blocks_openai_before_client_creation(monkeypatch):
    monkeypatch.setenv("OFFLINE", "true")
    monkeypatch.setenv("LLM_PROVIDER", "openai")
    monkeypatch.setenv("OPENAI_API_KEY", "configured-but-not-opted-in")

    def unexpected_openai_client(**_kwargs):
        pytest.fail("OpenAI client creation is forbidden in offline mode")

    monkeypatch.setattr(config, "OpenAI", unexpected_openai_client)

    with pytest.raises(ValueError, match="Offline mode is enabled"):
        config.get_llm()


def test_offline_mode_rejects_remote_ollama_host(monkeypatch):
    monkeypatch.setenv("OFFLINE", "true")
    monkeypatch.setenv("LLM_PROVIDER", "ollama")
    monkeypatch.setenv("OLLAMA_HOST", "http://192.0.2.10:11434")

    def unexpected_ollama_client(**_kwargs):
        pytest.fail("A remote Ollama client is forbidden in offline mode")

    monkeypatch.setattr(config.ollama, "Client", unexpected_ollama_client)

    with pytest.raises(ValueError, match="requires an Ollama host"):
        config.get_llm()


def test_offline_embedding_model_is_local_files_only(monkeypatch):
    captured = {}

    class FakeSentenceTransformer:
        def __init__(self, model_name, **kwargs):
            captured["model_name"] = model_name
            captured.update(kwargs)

    monkeypatch.setenv("OFFLINE", "true")
    monkeypatch.setattr(
        "sentence_transformers.SentenceTransformer",
        FakeSentenceTransformer,
    )

    config.get_embedding_model("test/model")

    assert captured == {
        "model_name": "test/model",
        "device": "cpu",
        "local_files_only": True,
    }


def test_offline_missing_embedding_cache_fails_without_download(monkeypatch):
    class MissingSentenceTransformer:
        def __init__(self, *_args, **_kwargs):
            raise OSError("model is not cached")

    monkeypatch.setenv("OFFLINE", "true")
    monkeypatch.setattr(
        "sentence_transformers.SentenceTransformer",
        MissingSentenceTransformer,
    )

    with pytest.raises(RuntimeError, match="not available in the local"):
        config.get_embedding_model("test/model")


def test_online_embedding_model_may_download(monkeypatch):
    captured = {}

    class FakeSentenceTransformer:
        def __init__(self, model_name, **kwargs):
            captured["model_name"] = model_name
            captured.update(kwargs)

    monkeypatch.setenv("OFFLINE", "false")
    monkeypatch.setattr(
        "sentence_transformers.SentenceTransformer",
        FakeSentenceTransformer,
    )

    config.get_embedding_model("test/model")

    assert captured["local_files_only"] is False


def test_embedding_model_identity_includes_resolved_revision(monkeypatch):
    monkeypatch.setenv("OFFLINE", "true")
    monkeypatch.setattr(
        config,
        "snapshot_download",
        lambda *_args, **_kwargs: "C:/cache/snapshots/abc123",
    )

    identity = config.get_embedding_model_identity("test/model")

    assert identity == "test/model@abc123"


def test_external_research_is_blocked_by_pipeline_in_offline_mode(monkeypatch):
    monkeypatch.setenv("OFFLINE", "true")
    monkeypatch.setattr(
        RagPipeline,
        "retrieve",
        lambda *_args, **_kwargs: pytest.fail(
            "retrieval must not run before offline research rejection"
        ),
    )

    with pytest.raises(RuntimeError, match="disabled in offline mode"):
        RagPipeline().process_query(
            "A question",
            allow_external_research=True,
        )
