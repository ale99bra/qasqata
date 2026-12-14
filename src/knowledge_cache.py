"""Persistent source-manifested knowledge-cache support."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import logging
from pathlib import Path
import sqlite3
import tempfile
from typing import Any, Dict, List, Optional

import numpy as np


LOG = logging.getLogger(__name__)
CACHE_FORMAT_VERSION = 1
PARSER_VERSION = 1
CHUNKER_VERSION = 1
RIGHTS_POLICY_VERSION = 1
SUPPORTED_EXTENSIONS = {".pdf", ".txt", ".md", ".docx", ".rtf"}


@dataclass
class CachedKnowledge:
    vectors: np.ndarray
    texts: List[str]
    metadata: List[Dict[str, Any]]
    source_warnings: List[str]


class KnowledgeCache:
    """Store a validated vector knowledge bank in one SQLite file."""

    def __init__(self, cache_root: Path) -> None:
        self.cache_root = cache_root.resolve()

    def cache_path_for(self, directory: Path) -> Path:
        directory_key = hashlib.sha256(
            str(directory.resolve()).encode("utf-8")
        ).hexdigest()
        return self.cache_root / directory_key / "knowledge.sqlite3"

    def source_signature(self, directory: Path) -> Dict[str, str]:
        """Return content hashes for every supported source file."""
        source_files: Dict[str, str] = {}
        for file_path in sorted(directory.rglob("*")):
            if (
                not file_path.is_file()
                or file_path.suffix.lower() not in SUPPORTED_EXTENSIONS
            ):
                continue
            digest = hashlib.sha256()
            with file_path.open("rb") as source:
                for chunk in iter(lambda: source.read(1024 * 1024), b""):
                    digest.update(chunk)
            source_files[
                file_path.relative_to(directory).as_posix()
            ] = digest.hexdigest()
        return source_files

    def build_manifest(
        self,
        directory: Path,
        embedding_model: str,
        chunk_size: int,
        chunk_overlap: int,
        dimension: int,
    ) -> Dict[str, Any]:
        return {
            "format_version": CACHE_FORMAT_VERSION,
            "parser_version": PARSER_VERSION,
            "chunker_version": CHUNKER_VERSION,
            "rights_policy_version": RIGHTS_POLICY_VERSION,
            "source_root": str(directory.resolve()),
            "source_files": self.source_signature(directory),
            "embedding_model": embedding_model,
            "chunk_size": chunk_size,
            "chunk_overlap": chunk_overlap,
            "dimension": dimension,
        }

    def load(
        self,
        directory: Path,
        embedding_model: str,
        chunk_size: int,
        chunk_overlap: int,
        dimension: int,
    ) -> Optional[CachedKnowledge]:
        cache_path = self.cache_path_for(directory)
        if not cache_path.is_file():
            return None

        expected = self.build_manifest(
            directory,
            embedding_model,
            chunk_size,
            chunk_overlap,
            dimension,
        )
        connection: Optional[sqlite3.Connection] = None
        try:
            connection = sqlite3.connect(cache_path)
            manifest_row = connection.execute(
                "SELECT manifest_json FROM cache_manifest WHERE id = 1"
            ).fetchone()
            if manifest_row is None:
                return None
            manifest = json.loads(manifest_row[0])
            if not self._manifest_matches(manifest, expected):
                return None

            vector_rows = connection.execute(
                "SELECT id, vector FROM vectors ORDER BY id"
            ).fetchall()
            chunk_rows = connection.execute(
                "SELECT id, text, metadata_json FROM chunks ORDER BY id"
            ).fetchall()
            if len(vector_rows) != len(chunk_rows):
                LOG.warning(
                    "Ignoring incomplete knowledge cache %s", cache_path
                )
                return None

            vectors = np.vstack([
                np.frombuffer(vector, dtype=np.float32).reshape(-1, dimension)
                for _, vector in vector_rows
            ]) if vector_rows else np.empty((0, dimension), dtype=np.float32)
            texts = [text for _, text, _ in chunk_rows]
            metadata = [
                json.loads(metadata_json)
                for _, _, metadata_json in chunk_rows
            ]
            source_warnings = manifest.get("source_warnings", [])
            if not isinstance(source_warnings, list):
                return None
            return CachedKnowledge(
                vectors=vectors,
                texts=texts,
                metadata=metadata,
                source_warnings=[
                    warning for warning in source_warnings
                    if isinstance(warning, str)
                ],
            )
        except (sqlite3.Error, json.JSONDecodeError, OSError, ValueError) as exc:
            LOG.warning("Ignoring invalid knowledge cache %s: %s", cache_path, exc)
            return None
        finally:
            if connection is not None:
                connection.close()

    def save(
        self,
        directory: Path,
        vectors: np.ndarray,
        texts: List[str],
        metadata: List[Dict[str, Any]],
        embedding_model: str,
        chunk_size: int,
        chunk_overlap: int,
        dimension: int,
        source_warnings: List[str],
    ) -> Path:
        """Atomically replace the knowledge cache for a source directory."""
        if len(texts) != len(metadata) or len(texts) != len(vectors):
            raise ValueError("Knowledge cache vectors, texts, and metadata must align")

        manifest = self.build_manifest(
            directory,
            embedding_model,
            chunk_size,
            chunk_overlap,
            dimension,
        )
        manifest["source_warnings"] = source_warnings
        cache_path = self.cache_path_for(directory)
        cache_path.parent.mkdir(parents=True, exist_ok=True)

        temporary_path: Optional[Path] = None
        connection: Optional[sqlite3.Connection] = None
        try:
            with tempfile.NamedTemporaryFile(
                dir=cache_path.parent,
                prefix="knowledge-",
                suffix=".tmp",
                delete=False,
            ) as temporary:
                temporary_path = Path(temporary.name)

            connection = sqlite3.connect(temporary_path)
            connection.executescript(
                """
                CREATE TABLE cache_manifest (
                    id INTEGER PRIMARY KEY CHECK (id = 1),
                    manifest_json TEXT NOT NULL
                );
                CREATE TABLE vectors (
                    id INTEGER PRIMARY KEY,
                    vector BLOB NOT NULL
                );
                CREATE TABLE chunks (
                    id INTEGER PRIMARY KEY,
                    text TEXT NOT NULL,
                    metadata_json TEXT NOT NULL
                );
                """
            )
            connection.execute(
                "INSERT INTO cache_manifest (id, manifest_json) VALUES (?, ?)",
                (1, json.dumps(manifest, ensure_ascii=False, sort_keys=True)),
            )
            for index, (vector, text, item_metadata) in enumerate(
                zip(vectors, texts, metadata)
            ):
                connection.execute(
                    "INSERT INTO vectors (id, vector) VALUES (?, ?)",
                    (index, np.asarray(vector, dtype=np.float32).tobytes()),
                )
                connection.execute(
                    "INSERT INTO chunks (id, text, metadata_json) VALUES (?, ?, ?)",
                    (
                        index,
                        text,
                        json.dumps(item_metadata, ensure_ascii=False),
                    ),
                )
            connection.commit()
            connection.close()
            connection = None
            temporary_path.replace(cache_path)
            temporary_path = None
            return cache_path
        finally:
            if connection is not None:
                connection.close()
            if temporary_path is not None:
                temporary_path.unlink(missing_ok=True)

    @staticmethod
    def _manifest_matches(
        manifest: Dict[str, Any],
        expected: Dict[str, Any],
    ) -> bool:
        keys = (
            "format_version",
            "parser_version",
            "chunker_version",
            "rights_policy_version",
            "source_root",
            "source_files",
            "embedding_model",
            "chunk_size",
            "chunk_overlap",
            "dimension",
        )
        return all(manifest.get(key) == expected[key] for key in keys)
