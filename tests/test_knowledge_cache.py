import numpy as np

import src.knowledge_cache as cache_module
from src.knowledge_cache import KnowledgeCache


def test_knowledge_cache_round_trip_preserves_vectors_and_metadata(tmp_path):
    directory = tmp_path / "documents"
    directory.mkdir()
    (directory / "notes.txt").write_text("Local document.", encoding="utf-8")
    cache = KnowledgeCache(tmp_path / "cache")
    vectors = np.asarray([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)

    cache.save(
        directory,
        vectors,
        ["first chunk", "second chunk"],
        [{"file_path": "documents/notes.txt", "page": 1}, {"page": 2}],
        embedding_model="test/model",
        chunk_size=500,
        chunk_overlap=50,
        dimension=2,
        source_warnings=["test warning"],
    )

    loaded = cache.load(
        directory,
        embedding_model="test/model",
        chunk_size=500,
        chunk_overlap=50,
        dimension=2,
    )

    assert loaded is not None
    assert np.array_equal(loaded.vectors, vectors)
    assert loaded.texts == ["first chunk", "second chunk"]
    assert loaded.metadata[0]["file_path"] == "documents/notes.txt"
    assert loaded.source_warnings == ["test warning"]


def test_knowledge_cache_rejects_changed_source_file(tmp_path):
    directory = tmp_path / "documents"
    directory.mkdir()
    source = directory / "notes.txt"
    source.write_text("Original.", encoding="utf-8")
    cache = KnowledgeCache(tmp_path / "cache")
    cache.save(
        directory,
        np.asarray([[1.0, 0.0]], dtype=np.float32),
        ["Original."],
        [{"file_path": "documents/notes.txt"}],
        embedding_model="test/model",
        chunk_size=500,
        chunk_overlap=50,
        dimension=2,
        source_warnings=[],
    )

    source.write_text("Changed.", encoding="utf-8")

    assert cache.load(
        directory,
        embedding_model="test/model",
        chunk_size=500,
        chunk_overlap=50,
        dimension=2,
    ) is None


def test_knowledge_cache_rejects_changed_embedding_model(tmp_path):
    directory = tmp_path / "documents"
    directory.mkdir()
    (directory / "notes.txt").write_text("Local document.", encoding="utf-8")
    cache = KnowledgeCache(tmp_path / "cache")
    cache.save(
        directory,
        np.asarray([[1.0, 0.0]], dtype=np.float32),
        ["Local document."],
        [{"file_path": "documents/notes.txt"}],
        embedding_model="test/model@revision-v1",
        chunk_size=500,
        chunk_overlap=50,
        dimension=2,
        source_warnings=[],
    )

    assert cache.load(
        directory,
        embedding_model="test/model@revision-v2",
        chunk_size=500,
        chunk_overlap=50,
        dimension=2,
    ) is None


def test_knowledge_cache_rejects_changed_parser_version(tmp_path, monkeypatch):
    directory = tmp_path / "documents"
    directory.mkdir()
    (directory / "notes.txt").write_text("Local document.", encoding="utf-8")
    cache = KnowledgeCache(tmp_path / "cache")
    monkeypatch.setattr(cache_module, "PARSER_VERSION", 1)
    cache.save(
        directory,
        np.asarray([[1.0, 0.0]], dtype=np.float32),
        ["Local document."],
        [{"file_path": "documents/notes.txt"}],
        embedding_model="test/model@revision",
        chunk_size=500,
        chunk_overlap=50,
        dimension=2,
        source_warnings=[],
    )

    monkeypatch.setattr(cache_module, "PARSER_VERSION", 2)

    assert cache.load(
        directory,
        embedding_model="test/model@revision",
        chunk_size=500,
        chunk_overlap=50,
        dimension=2,
    ) is None
