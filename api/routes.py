"""Query, upload, and backend health endpoints."""

import os
from pathlib import Path
from typing import Any, Dict, List, Tuple

from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from openai import APIError
from pydantic import BaseModel, Field

from src.config import get_llm
from src.document_parser import parse_document
from src.rag_pipeline import RagPipeline

router = APIRouter()
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DOCUMENTS_ROOT = PROJECT_ROOT / "documents"
SUPPORTED_EXTENSIONS = {".pdf", ".txt", ".md", ".docx", ".rtf"}
MAX_UPLOAD_BYTES = 25 * 1024 * 1024
_pipeline_cache: Dict[Path, Tuple[Tuple[Tuple[str, int, int], ...], RagPipeline]] = {}


class QueryRequest(BaseModel):
    question: str = Field(min_length=1)
    docs_path: str = "documents"
    k: int = Field(default=5, ge=1, le=20)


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

    documents: List[Dict[str, Any]] = []
    for file_path in directory.rglob("*"):
        if not file_path.is_file() or file_path.suffix.lower() not in SUPPORTED_EXTENSIONS:
            continue

        parsed = parse_document(str(file_path))
        metadata = dict(parsed.metadata)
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
    _pipeline_cache[directory] = (signature, pipeline)
    return pipeline


def _selected_model_name(provider: str) -> str:
    if provider == "openai":
        return os.getenv("OPENAI_MODEL", "gpt-4o-mini")
    return os.getenv("OLLAMA_DEFAULT_MODEL", "llama3.1")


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


@router.post("/query")
def query(request: QueryRequest) -> Dict[str, Any]:
    question = request.question.strip()
    if not question:
        raise HTTPException(status_code=422, detail="question must not be blank")
    directory = _resolve_docs_path(request.docs_path)

    try:
        pipeline = _load_pipeline(directory)
        result = pipeline.process_query(question, k=request.k)
    except (ConnectionError, ValueError) as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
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
        sources.append({
            "file_path": file_path,
            "page": page,
            "similarity_score": max(0.0, min(1.0, 1.0 - distance / 2.0)),
        })

    return {
        "answer": result["response"],
        "sources": sources,
        "model_used": result.get("model_used"),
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
