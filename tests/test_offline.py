import pytest
import subprocess
import sys
import os
from pathlib import Path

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


def test_embedding_model_uses_local_cache_without_network(monkeypatch):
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


def test_online_embedding_model_fetches_only_when_local_cache_missing(
    monkeypatch,
):
    calls = []

    class FakeSentenceTransformer:
        def __init__(self, _model_name, **kwargs):
            calls.append(kwargs["local_files_only"])
            if kwargs["local_files_only"]:
                raise OSError("model is not cached")

    monkeypatch.setenv("OFFLINE", "false")
    monkeypatch.setattr(
        "sentence_transformers.SentenceTransformer",
        FakeSentenceTransformer,
    )

    config.get_embedding_model("test/model")

    assert calls == [True, False]


def test_embedding_model_identity_includes_resolved_revision(monkeypatch):
    monkeypatch.setenv("OFFLINE", "true")
    monkeypatch.setattr(
        config,
        "snapshot_download",
        lambda *_args, **_kwargs: "C:/cache/snapshots/abc123",
    )

    identity = config.get_embedding_model_identity("test/model")

    assert identity == "test/model@abc123"


def test_embedding_model_identity_uses_local_cache_without_network(
    monkeypatch,
):
    calls = []

    def fake_snapshot_download(_model_name, *, local_files_only):
        calls.append(local_files_only)
        return "C:/cache/snapshots/abc123"

    monkeypatch.setenv("OFFLINE", "false")
    monkeypatch.setattr(config, "snapshot_download", fake_snapshot_download)

    identity = config.get_embedding_model_identity("test/model")

    assert identity == "test/model@abc123"
    assert calls == [True]


def test_embedding_model_identity_fetches_only_when_local_cache_missing(
    monkeypatch,
):
    calls = []

    def fake_snapshot_download(_model_name, *, local_files_only):
        calls.append(local_files_only)
        if local_files_only:
            from huggingface_hub.errors import LocalEntryNotFoundError

            raise LocalEntryNotFoundError("missing")
        return "C:/cache/snapshots/abc123"

    monkeypatch.setenv("OFFLINE", "false")
    monkeypatch.setattr(config, "snapshot_download", fake_snapshot_download)

    identity = config.get_embedding_model_identity("test/model")

    assert identity == "test/model@abc123"
    assert calls == [True, False]


def test_config_loads_project_hugging_face_cache_before_hub_import():
    env = os.environ.copy()
    env.pop("HF_HOME", None)
    env.pop("HF_HUB_CACHE", None)
    env.pop("HF_ENDPOINT", None)

    result = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import src.config as config; "
                "from huggingface_hub.constants import HF_HUB_CACHE; "
                "import os; "
                "config.snapshot_download = lambda *_args, **_kwargs: '/cache/snapshots/abc123'; "
                "print(os.getenv('HF_HOME')); "
                "print(HF_HUB_CACHE); "
                "print(config.get_embedding_model_identity())"
            ),
        ],
        check=True,
        capture_output=True,
        text=True,
        env=env,
        cwd=Path(__file__).resolve().parents[1],
    )

    lines = result.stdout.splitlines()
    hf_home = Path(lines[0])
    hf_hub_cache = Path(lines[1])
    assert hf_home.is_absolute()
    assert hf_hub_cache.is_absolute()
    assert hf_hub_cache.parent == hf_home
    assert hf_hub_cache.name == "hub"
    assert lines[2].startswith(
        "sentence-transformers/all-MiniLM-L6-v2@"
    )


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
