"""Query, upload, and backend health endpoints."""

import logging
import os
from pathlib import Path
import sqlite3
import time
from typing import Any, Dict, List, Literal, Tuple

from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from openai import APIError
from pydantic import BaseModel, Field

from populate_general_knowledge import Fetcher, collect_topic, slugify
from src.config import (
    get_embedding_model_identity,
    get_llm,
    is_offline_mode,
)
from src.document_parser import parse_document
from src.knowledge_cache import KnowledgeCache
from src.knowledge_sources import (
    is_policy_eligible_general_knowledge,
    wikipedia_attribution_metadata,
)
from src.rag_pipeline import RagPipeline, format_answer_with_sources


class OnlineModeResponse(BaseModel):
    is_offline: bool = True  # Default to offline mode

router = APIRouter()
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DOCUMENTS_ROOT = PROJECT_ROOT / "documents"
SUPPORTED_EXTENSIONS = {".pdf", ".txt", ".md", ".docx", ".rtf"}
MAX_UPLOAD_BYTES = 25 * 1024 * 1024
_pipeline_cache: Dict[Path, Tuple[Tuple[Tuple[str, int, int], ...], RagPipeline]] = {}
LOG = logging.getLogger(__name__)


def _knowledge_cache_root() -> Path:
    configured = Path(os.getenv("KNOWLEDGE_CACHE_DIR", ".cache/knowledge"))
    if configured.is_absolute():
        return configured
    return PROJECT_ROOT / configured


class QueryRequest(BaseModel):
    question: str = Field(min_length=1)
    docs_path: str = "documents"
    k: int = Field(default=5, ge=1, le=20)
    allow_external_research: bool = False
    allow_model_knowledge: bool = False


class CollectionRequest(BaseModel):
    topics: List[str] = Field(min_length=1, max_length=10)
    num_articles: int = Field(default=3, ge=1, le=10)
    sources: List[Literal["wikidata", "wikipedia"]] = Field(
        default_factory=lambda: ["wikidata", "wikipedia"],
        min_length=1,
    )
    dry_run: bool = True
    append: bool = False


def _resolve_docs_path(docs_path: str, require_existing: bool = True) -> Path:
    requested = Path(docs_path)
    resolved = (requested if requested.is_absolute() else PROJECT_ROOT / requested).resolve()
    try:
        resolved.relative_to(DOCUMENTS_ROOT.resolve())
    except ValueError as exc:
        raise HTTPException(
            status_code=400,
            detail="docs_path must be documents/ or a subdirectory of it",
        ) from exc
    if require_existing and not resolved.is_dir():
        raise HTTPException(status_code=404, detail=f"Documents directory not found: {docs_path}")
    return resolved


def _directory_signature(directory: Path) -> Tuple[Tuple[str, int, int], ...]:
    files = (
        file_path
        for file_path in directory.rglob("*")
        if file_path.is_file() and file_path.suffix.lower() in SUPPORTED_EXTENSIONS
    )
    return tuple(
        sorted(
            (
                str(file_path),
                file_path.stat().st_mtime_ns,
                file_path.stat().st_size,
            )
            for file_path in files
        )
    )


def _load_pipeline(directory: Path, force_reload: bool = False) -> RagPipeline:
    signature = _directory_signature(directory)
    cached = _pipeline_cache.get(directory)
    if cached and cached[0] == signature and not force_reload:
        return cached[1]

    cache_enabled = os.getenv("KNOWLEDGE_CACHE_ENABLED", "true").lower() in {
        "true",
        "1",
        "yes",
    }
    cache = KnowledgeCache(_knowledge_cache_root())
    embedding_model = get_embedding_model_identity()
    chunk_size = 500
    chunk_overlap = 50
    if cache_enabled:
        cached_knowledge = cache.load(
            directory,
            embedding_model,
            chunk_size,
            chunk_overlap,
            dimension=384,
        )
        if cached_knowledge is not None:
            pipeline = RagPipeline.from_cached_data(
                cached_knowledge.vectors,
                cached_knowledge.texts,
                cached_knowledge.metadata,
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap,
            )
            pipeline.source_warnings = cached_knowledge.source_warnings
            _pipeline_cache[directory] = (signature, pipeline)
            LOG.info("Loaded persisted knowledge cache for %s", directory)
            return pipeline

    documents: List[Dict[str, Any]] = []
    source_warnings = []
    for file_path in directory.rglob("*"):
        if not file_path.is_file() or file_path.suffix.lower() not in SUPPORTED_EXTENSIONS:
            continue

        parsed = parse_document(str(file_path))
        metadata = dict(parsed.metadata)
        try:
            file_path.resolve().relative_to(
                (DOCUMENTS_ROOT / "general_knowledge").resolve()
            )
            is_general_knowledge_file = True
        except ValueError:
            is_general_knowledge_file = False
        if (
            is_general_knowledge_file
            and metadata.get("source")
            and not is_policy_eligible_general_knowledge(metadata)
        ):
            warning = (
                f"Skipped {file_path.relative_to(PROJECT_ROOT).as_posix()}: "
                "source rights or attribution are missing or outside the configured policy."
            )
            source_warnings.append(warning)
            LOG.warning("%s", warning)
            continue
        if (
            is_general_knowledge_file
            and metadata.get("source") == "Wikipedia API"
            and is_policy_eligible_general_knowledge(metadata)
        ):
            article_title = metadata.get("article_title") or file_path.stem
            metadata.update(wikipedia_attribution_metadata(str(article_title)))
            metadata["source"] = "Wikipedia"
            metadata["content_change_notice"] = (
                "Legacy local copy; its exact Wikipedia revision was not recorded. "
                "See article history for revision details. The generated answer "
                "may summarize or adapt the text."
            )
        page_texts = metadata.pop("page_texts", None)
        metadata["file_path"] = file_path.relative_to(PROJECT_ROOT).as_posix()

        if page_texts is not None:
            for page_number, page_text in enumerate(page_texts, start=1):
                if page_text.strip():
                    documents.append({
                        "content": page_text,
                        "metadata": {**metadata, "page": page_number},
                    })
        elif parsed.content.strip():
            documents.append({"content": parsed.content, "metadata": metadata})

    pipeline = RagPipeline()
    pipeline.add_documents(documents, replace_existing=True)
    pipeline.source_warnings = source_warnings
    if cache_enabled:
        embedding_store = getattr(pipeline, "embedding_store", None)
        if embedding_store is not None:
            vectors, texts, metadata = embedding_store.export_cached_data()
            try:
                cache.save(
                    directory,
                    vectors,
                    texts,
                    metadata,
                    embedding_model,
                    chunk_size,
                    chunk_overlap,
                    dimension=384,
                    source_warnings=source_warnings,
                )
                LOG.info("Saved persisted knowledge cache for %s", directory)
            except (OSError, sqlite3.Error, TypeError, ValueError) as exc:
                LOG.warning(
                    "Could not persist knowledge cache for %s: %s",
                    directory,
                    exc,
                )
    _pipeline_cache[directory] = (signature, pipeline)
    return pipeline


def _selected_model_name(provider: str) -> str:
    if provider == "openai":
        return os.getenv("OPENAI_MODEL", "gpt-4o-mini")
    return os.getenv("OLLAMA_DEFAULT_MODEL", "llama3.1")


def _provenance_notice(result: Dict[str, Any]) -> str:
    """Describe which evidence was fetched and the limits of local-file rights checks."""
    local_sources = result.get("context_chunks", [])
    external_sources = result.get("research_sources", [])
    candidates = result.get("research_candidates", [])
    research_attempted = bool(result.get("research_attempted"))
    model_knowledge_used = bool(result.get("model_knowledge_used"))
    retrieval_metadata = result.get("retrieval_metadata", {})
    had_retrieval = bool(
        isinstance(retrieval_metadata, dict)
        and retrieval_metadata.get("num_retrieved_chunks", 0)
    )

    if model_knowledge_used:
        return (
            "No usable source text was found. This answer comes from the model's "
            "general knowledge, is not source-verified, and may be inaccurate or outdated."
        )
    if external_sources:
        if local_sources:
            evidence_notice = (
                "This answer uses retrieved local documents and approved external "
                "source text shown in its references."
            )
        elif had_retrieval:
            evidence_notice = (
                "No local passages met the relevance threshold. This answer uses "
                "approved external source text shown in its references."
            )
        else:
            evidence_notice = (
                "This answer uses approved external source text shown in its references."
            )
    elif candidates:
        if local_sources:
            evidence_notice = (
                "The answer is grounded in retrieved local documents. External "
                "bibliographic metadata was fetched as a research lead; it was "
                "not used as answer evidence, and linked work text was not fetched."
            )
        else:
            local_status = (
                "No local passages met the relevance threshold"
                if had_retrieval
                else "No local passages were retrieved"
            )
            evidence_notice = (
                "No external source text was used. "
                f"{local_status}. External bibliographic metadata was fetched "
                "as a research lead, but was not used as answer evidence; the "
                "system will not use model general knowledge as answer evidence. "
                "Linked work text was not fetched."
            )
    elif research_attempted:
        if local_sources:
            evidence_notice = (
                "External research was attempted, but no approved external source "
                "text was used. The answer uses retrieved local documents."
            )
        else:
            local_status = (
                "no local passages met the relevance threshold"
                if had_retrieval
                else "no local passages were retrieved"
            )
            evidence_notice = (
                "External research was attempted, but no approved external source "
                f"text was used and {local_status}. The system will not use model "
                "general knowledge as answer evidence."
            )
    elif local_sources:
        evidence_notice = (
            "No external sources were searched or fetched for this query. The "
            "answer is grounded in retrieved local documents."
        )
    else:
        local_status = (
            "No relevant local passages were found"
            if had_retrieval
            else "No local passages were retrieved"
        )
        evidence_notice = (
            "No external sources were searched or fetched for this query. "
            f"{local_status}. The system will not use model general knowledge as "
            "answer evidence."
        )

    wikipedia_used = any(
        item.get("metadata", {}).get("source") in {"Wikipedia", "Wikipedia API"}
        for item in list(local_sources) + list(external_sources)
        if isinstance(item, dict) and isinstance(item.get("metadata"), dict)
    )
    if wikipedia_used:
        evidence_notice += (
            " Wikipedia text is attributed under its default CC BY-SA 4.0 license; "
            "check page-specific notices. The system does not claim ownership of "
            "it. Third-party exceptions may apply, and "
            "the AI-generated answer may summarize or adapt it, so share-alike "
            "terms may apply."
        )

    return (
        evidence_notice
        + " The system does not verify ownership or grant rights to local files; "
        "ensure you have permission to use them."
    )


@router.get("/health")
def health() -> Dict[str, Any]:
    provider = os.getenv("LLM_PROVIDER", "ollama").lower()
    model_name = _selected_model_name(provider)
    try:
        backend = get_llm(provider=provider, model_name=model_name)
        if provider == "openai":
            backend["client"].models.list()
        return {
            "status": "healthy",
            "provider": backend["provider"],
            "model": backend["model"],
            "backend": {
                "host": backend["config"]["host"],
            },
        }
    except (ConnectionError, ValueError, APIError) as exc:
        raise HTTPException(
            status_code=503,
            detail={
                "status": "unhealthy",
                "provider": provider,
                "model": model_name,
                "error": str(exc),
            },
        ) from exc


@router.get("/folders")
def list_document_folders() -> Dict[str, List[str]]:
    root = DOCUMENTS_ROOT.resolve()
    folders = {"documents"}
    if root.is_dir():
        for directory in root.rglob("*"):
            if not directory.is_dir() or directory.is_symlink():
                continue
            try:
                relative_directory = directory.resolve().relative_to(root)
            except ValueError:
                continue
            folders.add((Path("documents") / relative_directory).as_posix())
    return {"folders": sorted(folders)}


@router.post("/query")
def query(request: QueryRequest) -> Dict[str, Any]:
    question = request.question.strip()
    if not question:
        raise HTTPException(status_code=422, detail="question must not be blank")
    started_at = time.perf_counter()
    directory = _resolve_docs_path(request.docs_path)

    try:
        if request.allow_external_research and is_offline_mode():
            raise HTTPException(
                status_code=409,
                detail="External research is disabled in offline mode.",
            )
        health()
        pipeline = _load_pipeline(directory)
        query_options = {}
        if request.allow_external_research:
            query_options["allow_external_research"] = True
        if request.allow_model_knowledge:
            query_options["allow_model_knowledge"] = True
        result = pipeline.process_query(
            question,
            k=request.k,
            **query_options,
        )
    except (ConnectionError, ValueError) as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except APIError as exc:
        raise HTTPException(
            status_code=502,
            detail=f"LLM provider returned an API error: {exc}",
        ) from exc
    except (FileNotFoundError, PermissionError, RuntimeError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    sources = []
    seen_sources = set()
    for chunk in result["context_chunks"]:
        metadata = chunk.get("metadata", {})
        file_path = metadata.get("file_path")
        if not file_path:
            continue
        page = metadata.get("page")
        key = (file_path, page)
        if key in seen_sources:
            continue
        seen_sources.add(key)
        distance = float(chunk.get("distance", 0.0))
        source_details = {
            field: metadata[field]
            for field in (
                "source",
                "article_title",
                "source_url",
                "source_license",
                "license_url",
                "rights_scope",
                "rights_evidence",
                "references",
                "authors",
                "topic",
                "date_collected",
                "collection_method",
                "attribution_text",
                "source_history_url",
                "source_revision_url",
                "source_revision_id",
                "source_revision_timestamp",
                "content_change_notice",
            )
            if metadata.get(field) not in (None, "")
        }
        sources.append({
            "file_path": file_path,
            **source_details,
            "page": page,
            "similarity_score": max(0.0, min(1.0, 1.0 - distance / 2.0)),
        })
    for research_source in result.get("research_sources", []):
        metadata = research_source.get("metadata", {})
        source_url = metadata.get("source_url")
        if not source_url:
            continue
        key = ("research", metadata.get("source_id") or source_url)
        if key in seen_sources:
            continue
        seen_sources.add(key)
        sources.append({
            "reference_type": "external_research",
            **metadata,
            "page": None,
            "similarity_score": None,
        })

    research_warnings = list(result.get("research_warnings", []))
    research_warnings.extend(getattr(pipeline, "source_warnings", []))
    return {
        "answer": result["response"],
        "answer_with_sources": format_answer_with_sources(
            result["response"],
            result.get("citations", []),
        ),
        "provenance_notice": _provenance_notice(result),
        "elapsed_ms": round((time.perf_counter() - started_at) * 1000),
        "sources": sources,
        "research_candidates": result.get("research_candidates", []),
        "model_used": result.get("model_used"),
        "external_research_attempted": bool(result.get("research_attempted")),
        "external_research_used": bool(result.get("research_sources")),
        "model_knowledge_used": bool(result.get("model_knowledge_used")),
        "research_warnings": research_warnings,
    }


@router.post("/collect")
def collect(request: CollectionRequest) -> Dict[str, Any]:
    if is_offline_mode():
        raise HTTPException(
            status_code=409,
            detail="General knowledge collection is disabled in offline mode.",
        )
    topics = [topic.strip() for topic in request.topics]
    if any(not topic for topic in topics):
        raise HTTPException(status_code=422, detail="topics must not contain blank values")
    if any(len(topic) > 100 for topic in topics):
        raise HTTPException(status_code=422, detail="each topic must be at most 100 characters")
    if not request.sources:
        raise HTTPException(status_code=422, detail="select at least one collection source")

    output_dir = DOCUMENTS_ROOT / "general_knowledge"
    fetcher = Fetcher()
    results = []
    errors = []
    for topic in dict.fromkeys(topics):
        source_errors = []
        try:
            count = collect_topic(
                topic=topic,
                output_dir=output_dir,
                num_articles=request.num_articles,
                sources=request.sources,
                urls=[],
                pdf_urls=[],
                rss_feeds=[],
                dry_run=request.dry_run,
                append=request.append,
                fetcher=fetcher,
                errors=source_errors,
            )
            results.append({
                "topic": topic,
                "documents_collected": count,
                "folder": (Path("documents") / "general_knowledge" / slugify(topic)).as_posix(),
                "warnings": source_errors,
            })
        except (OSError, RuntimeError, ValueError) as exc:
            errors.append({"topic": topic, "error": str(exc)})
            results.append({
                "topic": topic,
                "documents_collected": 0,
                "folder": (Path("documents") / "general_knowledge" / slugify(topic)).as_posix(),
                "error": str(exc),
                "warnings": source_errors,
            })

    return {
        "dry_run": request.dry_run,
        "results": results,
        "total_documents": sum(result["documents_collected"] for result in results),
        "errors": errors,
    }


@router.post("/upload")
async def upload(
    files: List[UploadFile] = File(..., alias="file"),
    directory: str = Form(default="documents"),
) -> Dict[str, Any]:
    if not files:
        raise HTTPException(status_code=422, detail="At least one file is required")

    target_directory = _resolve_docs_path(directory, require_existing=False)
    target_directory.mkdir(parents=True, exist_ok=True)
    targets = []
    for uploaded_file in files:
        filename = Path(uploaded_file.filename or "").name
        if not filename or filename in {".", ".."}:
            raise HTTPException(status_code=400, detail="Each upload must have a filename")
        suffix = Path(filename).suffix.lower()
        if suffix not in SUPPORTED_EXTENSIONS:
            raise HTTPException(
                status_code=415,
                detail=f"Unsupported file type '{suffix}'. Supported: {sorted(SUPPORTED_EXTENSIONS)}",
            )
        target = target_directory / filename
        if target.exists() or target in targets:
            raise HTTPException(status_code=409, detail=f"File already exists: {filename}")
        targets.append(target)

    file_contents = []
    for uploaded_file in files:
        contents = await uploaded_file.read(MAX_UPLOAD_BYTES + 1)
        if len(contents) > MAX_UPLOAD_BYTES:
            raise HTTPException(
                status_code=413,
                detail=f"{uploaded_file.filename} exceeds the 25 MiB upload limit",
            )
        file_contents.append(contents)

    try:
        written_targets = []
        for contents, target in zip(file_contents, targets):
            with target.open("xb") as destination:
                written_targets.append(target)
                destination.write(contents)
        pipeline = _load_pipeline(target_directory, force_reload=True)
    except (OSError, RuntimeError, ValueError) as exc:
        for target in written_targets:
            target.unlink(missing_ok=True)
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    return {
        "uploaded_files": [target.relative_to(PROJECT_ROOT).as_posix() for target in targets],
        "indexed_chunks": pipeline.statistics["store_stats"]["store_size"],
    }


@router.get("/online-mode")
def get_online_mode() -> OnlineModeResponse:
    """Return the current online/offline mode setting."""
    return {
        "is_offline": os.getenv("OFFLINE", "true").lower().strip() in {"true", "1", "yes"},
    }
