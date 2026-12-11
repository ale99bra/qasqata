"""Evaluate retrieval quality using an isolated, local benchmark corpus."""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import re
import tempfile
import time
from typing import Any, Dict, List, Optional, Protocol, Sequence, Set, Tuple

from src.document_parser import parse_document
from src.rag_pipeline import (
    MIN_LOCAL_EVIDENCE_SIMILARITY,
    RagPipeline,
    format_answer_with_sources,
)


DATASET_PATH = (
    Path(__file__).resolve().parent
    / "tests"
    / "fixtures"
    / "retrieval_eval.json"
)


class RetrievalPipeline(Protocol):
    """Minimal interface needed by the retrieval evaluator."""

    def add_documents(
        self,
        documents: List[Dict[str, Any]],
        replace_existing: bool,
    ) -> int: ...

    def retrieve(
        self,
        query: str,
        k: int,
    ) -> List[Dict[str, Any]]: ...


ABSTENTION_TEXT = "I couldn't support an answer"
TOKEN_PATTERN = re.compile(r"[a-z0-9]+(?:['’-][a-z0-9]+)?", re.IGNORECASE)
URL_PATTERN = re.compile(r"https?://\S+", re.IGNORECASE)
CITATION_MARKER_PATTERN = re.compile(
    r"\[\d+\]|\b(?:sources|references)\s*:",
    re.IGNORECASE,
)
ABSTENTION_PATTERN = re.compile(
    r"\b(?:not sure|don't know|do not know|can't answer|cannot answer|"
    r"unable to answer|couldn't support an answer|not enough evidence)\b",
    re.IGNORECASE,
)
GROUNDING_STOP_WORDS = frozenset({
    "about", "after", "also", "and", "are", "because", "been", "before",
    "being", "but", "can", "could", "does", "during", "each", "from",
    "have", "into", "its", "more", "most", "only", "other", "should",
    "some", "such", "than", "that", "the", "their", "them", "then",
    "there", "these", "they", "this", "through", "under", "using", "was",
    "were", "what", "when", "where", "which", "while", "with", "would",
})


def _case_labels(case: Dict[str, Any]) -> Tuple[Dict[str, int], bool]:
    """Return graded relevance and answerability, supporting legacy ID lists."""
    raw_ids = case.get("relevant_document_ids")
    raw_grades = case.get("relevance_grades")
    if raw_ids is not None and (
        not isinstance(raw_ids, list)
        or not all(isinstance(item, str) for item in raw_ids)
        or len(raw_ids) != len(set(raw_ids))
    ):
        raise ValueError("relevant_document_ids must be a list of unique strings.")

    if raw_grades is None:
        if raw_ids is None:
            raise ValueError(
                "Each query must define relevant_document_ids or relevance_grades."
            )
        grades = {document_id: 1 for document_id in raw_ids}
    else:
        if not isinstance(raw_grades, dict):
            raise ValueError("relevance_grades must be an object mapping IDs to grades.")
        grades = {}
        for document_id, grade in raw_grades.items():
            if not isinstance(document_id, str):
                raise ValueError("Relevance grade document IDs must be strings.")
            if isinstance(grade, bool) or not isinstance(grade, int) or grade not in (0, 1, 2):
                raise ValueError("Relevance grades must be integers: 0, 1, or 2.")
            grades[document_id] = grade

    positive_ids = {document_id for document_id, grade in grades.items() if grade > 0}
    if raw_ids is not None and set(raw_ids) != positive_ids:
        raise ValueError(
            "relevant_document_ids must match the IDs with positive relevance grades."
        )

    answerable = case.get("answerable", bool(positive_ids))
    if not isinstance(answerable, bool):
        raise ValueError("answerable must be a boolean when provided.")
    if answerable != bool(positive_ids):
        raise ValueError(
            "answerable must be true exactly when at least one document has "
            "positive relevance."
        )
    return grades, answerable


def _validate_dataset(data: Any) -> Dict[str, Any]:
    if not isinstance(data, dict):
        raise ValueError("Evaluation dataset must be a JSON object.")
    documents = data.get("documents")
    queries = data.get("queries")
    if not isinstance(documents, list) or not documents:
        raise ValueError("Evaluation dataset must contain a non-empty documents list.")
    if not isinstance(queries, list) or not queries:
        raise ValueError("Evaluation dataset must contain a non-empty queries list.")

    document_ids: Set[str] = set()
    for document in documents:
        if (
            not isinstance(document, dict)
            or not isinstance(document.get("id"), str)
            or not document["id"].strip()
            or not isinstance(document.get("content"), str)
            or not document["content"].strip()
        ):
            raise ValueError("Each evaluation document needs a non-empty id and content.")
        if document["id"] in document_ids:
            raise ValueError(f"Duplicate evaluation document id: {document['id']}")
        document_ids.add(document["id"])

    for index, case in enumerate(queries):
        if (
            not isinstance(case, dict)
            or not isinstance(case.get("query"), str)
            or not case["query"].strip()
        ):
            raise ValueError(f"Evaluation query {index} needs non-empty query text.")
        grades, _ = _case_labels(case)
        unknown_ids = set(grades) - document_ids
        if unknown_ids:
            raise ValueError(
                f"Query {index} references unknown document IDs: "
                f"{sorted(unknown_ids)}"
            )
    return data


def load_dataset(path: Path = DATASET_PATH) -> Dict[str, Any]:
    """Load and validate either graded cases or legacy relevant-ID lists."""
    return _validate_dataset(json.loads(path.read_text(encoding="utf-8")))


def _percentile(values: Sequence[float], percentile: float) -> Optional[float]:
    """Return a nearest-rank percentile, or None when no samples are available."""
    if not values:
        return None
    ordered = sorted(values)
    rank = max(1, math.ceil(percentile * len(ordered)))
    return ordered[rank - 1]


def _dcg(grades: Sequence[int]) -> float:
    return sum(
        (2**grade - 1) / math.log2(rank + 1)
        for rank, grade in enumerate(grades, start=1)
    )


def retrieval_metrics(
    results: Sequence[Dict[str, Any]],
    k: int,
) -> Dict[str, Any]:
    """Calculate macro ranking metrics and no-match/latency metrics.

    Ranking metrics are averaged over answerable queries. Precision@k uses k
    as its denominator even when fewer than k unique documents were returned.
    """
    if k < 1:
        raise ValueError("k must be at least one.")
    if not results:
        raise ValueError("At least one query result is required.")

    answerable_count = 0
    unanswerable_count = 0
    recall_scores: List[float] = []
    precision_scores: List[float] = []
    hit_scores: List[float] = []
    reciprocal_rank_scores: List[float] = []
    ndcg_scores: List[float] = []
    no_match_scores: List[float] = []
    latencies: List[float] = []
    case_reports = []

    for result in results:
        grades, answerable = _case_labels(result)
        ranked = list(dict.fromkeys(result.get("retrieved_document_ids", [])))[:k]
        relevant_ids = {document_id for document_id, grade in grades.items() if grade > 0}
        retrieved_grades = [grades.get(document_id, 0) for document_id in ranked]

        if answerable:
            answerable_count += 1
            found = relevant_ids.intersection(ranked)
            recall = len(found) / len(relevant_ids)
            precision = len(found) / k
            hit = float(bool(found))
            first_relevant_rank = next(
                (
                    rank
                    for rank, document_id in enumerate(ranked, start=1)
                    if document_id in relevant_ids
                ),
                None,
            )
            reciprocal_rank = (
                1 / first_relevant_rank if first_relevant_rank is not None else 0.0
            )
            ideal_grades = sorted(
                (grade for grade in grades.values() if grade > 0),
                reverse=True,
            )[:k]
            ideal_dcg = _dcg(ideal_grades)
            ndcg = _dcg(retrieved_grades) / ideal_dcg if ideal_dcg else 0.0
            recall_scores.append(recall)
            precision_scores.append(precision)
            hit_scores.append(hit)
            reciprocal_rank_scores.append(reciprocal_rank)
            ndcg_scores.append(ndcg)
        else:
            unanswerable_count += 1
            no_match = result.get("predicted_no_match", not ranked)
            if not isinstance(no_match, bool):
                raise ValueError("predicted_no_match must be a boolean.")
            no_match_scores.append(float(no_match))
            recall = precision = reciprocal_rank = ndcg = None
            hit = 0.0

        latency = result.get("latency_ms")
        if latency is not None:
            latency = float(latency)
            if not math.isfinite(latency) or latency < 0:
                raise ValueError("latency_ms values must be finite and non-negative.")
            latencies.append(latency)

        case_reports.append({
            "query": result["query"],
            "answerable": answerable,
            "relevance_grades": grades,
            "retrieved_document_ids": ranked,
            "recall_at_k": recall,
            "precision_at_k": precision,
            "hit_at_k": bool(hit),
            "reciprocal_rank": reciprocal_rank,
            "ndcg_at_k": ndcg,
            "predicted_no_match": (
                result.get("predicted_no_match") if not answerable else None
            ),
            "latency_ms": latency,
        })

    def mean(values: Sequence[float]) -> Optional[float]:
        return sum(values) / len(values) if values else None

    return {
        "query_count": len(results),
        "answerable_query_count": answerable_count,
        "unanswerable_query_count": unanswerable_count,
        f"recall_at_{k}": mean(recall_scores),
        f"mrr_at_{k}": mean(reciprocal_rank_scores),
        f"precision_at_{k}": mean(precision_scores),
        f"hit_rate_at_{k}": mean(hit_scores),
        f"ndcg_at_{k}": mean(ndcg_scores),
        "recall_at_k": mean(recall_scores),
        "mrr_at_k": mean(reciprocal_rank_scores),
        "no_match_accuracy": mean(no_match_scores),
        "retrieval_latency_ms": {
            "p50_ms": _percentile(latencies, 0.50),
            "p95_ms": _percentile(latencies, 0.95),
            "sample_count": len(latencies),
            "percentile_method": "nearest rank",
        },
        "cases": case_reports,
    }


def _score_from_distance(distance: Any) -> Optional[float]:
    try:
        value = float(distance)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(value):
        return None
    return max(0.0, min(1.0, 1.0 - value / 2.0))


def _ranked_document_ids(
    retrieved: Sequence[Dict[str, Any]],
) -> Tuple[List[str], List[float]]:
    ids: List[str] = []
    scores: List[float] = []
    seen: Set[str] = set()
    for item in retrieved:
        metadata = item.get("metadata")
        if not isinstance(metadata, dict):
            continue
        document_id = metadata.get("eval_document_id")
        if not isinstance(document_id, str) or document_id in seen:
            continue
        seen.add(document_id)
        ids.append(document_id)
        score = _score_from_distance(item.get("distance"))
        if score is not None:
            scores.append(score)
    return ids, scores


def _token_overlap(answer: str, context: str) -> Optional[float]:
    answer_tokens = {
        token.casefold()
        for token in TOKEN_PATTERN.findall(answer)
        if len(token) > 2 and token.casefold() not in GROUNDING_STOP_WORDS
    }
    if not answer_tokens:
        return None
    context_tokens = {
        token.casefold()
        for token in TOKEN_PATTERN.findall(context)
        if len(token) > 2 and token.casefold() not in GROUNDING_STOP_WORDS
    }
    return len(answer_tokens.intersection(context_tokens)) / len(answer_tokens)


def _looks_like_abstention(answer: str) -> bool:
    return bool(ABSTENTION_PATTERN.search(answer))


def _rate(passed: int, checked: int) -> Optional[float]:
    return passed / checked if checked else None


def _run_generation_checks(
    pipeline: RetrievalPipeline,
    queries: Sequence[Dict[str, Any]],
    k: int,
) -> Dict[str, Any]:
    deterministic_no_context_checks = []
    deterministic_citation_checks = []
    heuristic_cases = []
    generation_cases = []
    model_names = set()
    process_query = getattr(pipeline, "process_query", None)
    if not callable(process_query):
        raise TypeError(
            "The selected pipeline does not support process_query generation."
        )

    for case in queries:
        _, case_answerable = _case_labels(case)
        result = process_query(
            case["query"],
            k=k,
            allow_external_research=False,
            allow_model_knowledge=False,
        )
        answer = str(result.get("response") or "")
        context_chunks = result.get("context_chunks") or []
        citations = result.get("citations") or []
        has_context = bool(context_chunks)
        abstains = answer.startswith(ABSTENTION_TEXT)
        formatted_answer = format_answer_with_sources(answer, citations)

        if not has_context:
            deterministic_no_context_checks.append(
                abstains and not citations
            )
            deterministic_citation_checks.append(
                not citations and "Sources:\n" not in formatted_answer
            )
        else:
            deterministic_citation_checks.append(
                bool(citations)
                and all(citation in formatted_answer for citation in citations)
            )

        context_text = "\n".join(
            str(chunk.get("content") or "")
            for chunk in context_chunks
            if isinstance(chunk, dict)
        )
        overlap = _token_overlap(answer, context_text) if has_context else None
        inline_urls = URL_PATTERN.findall(answer)
        citation_markers = CITATION_MARKER_PATTERN.findall(answer)
        abstention_phrase = _looks_like_abstention(answer)
        heuristic_cases.append({
            "query": case["query"],
            "answerable": case_answerable,
            "context_chunk_count": len(context_chunks),
            "grounding_token_overlap": overlap,
            "contains_inline_url": bool(inline_urls),
            "unexpected_citation_marker_count": len(inline_urls) + len(citation_markers),
            "abstention_phrase_detected": abstention_phrase,
        })
        if result.get("model_used"):
            model_names.add(str(result["model_used"]))
        generation_cases.append({
            "query": case["query"],
            "answerable": case_answerable,
            "model_used": result.get("model_used"),
            "context_chunk_count": len(context_chunks),
            "citation_count": len(citations),
            "no_context_abstention": (
                abstains and not citations if not has_context else None
            ),
            "citation_references_rendered": deterministic_citation_checks[-1],
            "answer": answer,
        })

    overlaps = [
        case["grounding_token_overlap"]
        for case in heuristic_cases
        if case["grounding_token_overlap"] is not None
    ]
    unanswerable = [
        case for case in heuristic_cases if case["answerable"] is False
    ]
    unanswerable_abstentions = sum(
        case["abstention_phrase_detected"] for case in unanswerable
    )

    return {
        "provider_models_used": sorted(model_names),
        "deterministic": {
            "no_context_abstention": {
                "checked": len(deterministic_no_context_checks),
                "passed": sum(deterministic_no_context_checks),
                "pass_rate": _rate(
                    sum(deterministic_no_context_checks),
                    len(deterministic_no_context_checks),
                ),
            },
            "citation_references_rendered_or_absent_without_context": {
                "checked": len(deterministic_citation_checks),
                "passed": sum(deterministic_citation_checks),
                "pass_rate": _rate(
                    sum(deterministic_citation_checks),
                    len(deterministic_citation_checks),
                ),
            },
        },
        "heuristic": {
            "mean_grounding_token_overlap": (
                sum(overlaps) / len(overlaps) if overlaps else None
            ),
            "unanswerable_abstention_phrase_rate": _rate(
                unanswerable_abstentions,
                len(unanswerable),
            ),
            "inline_url_count": sum(
                case["contains_inline_url"] for case in heuristic_cases
            ),
            "unexpected_citation_marker_count": sum(
                case["unexpected_citation_marker_count"]
                for case in heuristic_cases
            ),
            "cases": heuristic_cases,
        },
        "llm_graded": {
            "status": "not_run",
            "note": (
                "The configured model generated answers but was not used as a judge. "
                "Token overlap and abstention-phrase detection are heuristics."
            ),
        },
        "cases": generation_cases,
    }


def evaluate_dataset(
    dataset: Dict[str, Any],
    k: int = 3,
    with_generation: bool = False,
) -> Dict[str, Any]:
    """Evaluate in a fresh pipeline using corpus files isolated in a temp dir."""
    if k < 1:
        raise ValueError("k must be at least one.")
    dataset = _validate_dataset(dataset)

    with tempfile.TemporaryDirectory(prefix="rag-retrieval-eval-") as temp_dir:
        isolated_root = Path(temp_dir)
        isolated_documents = isolated_root / "documents"
        isolated_documents.mkdir()
        pipeline = RagPipeline()
        documents = []
        for index, item in enumerate(dataset["documents"]):
            file_path = isolated_documents / f"document-{index:04d}.txt"
            file_path.write_text(item["content"], encoding="utf-8")
            parsed = parse_document(str(file_path))
            documents.append({
                "content": parsed.content,
                "metadata": {
                    "eval_document_id": item["id"],
                    "file_path": str(file_path),
                },
            })

        indexed_chunk_count = pipeline.add_documents(
            documents,
            replace_existing=True,
        )
        retrieval_results = []
        for case in dataset["queries"]:
            grades, answerable = _case_labels(case)
            started_at = time.perf_counter()
            retrieved = pipeline.retrieve(case["query"], k=k)
            latency_ms = (time.perf_counter() - started_at) * 1000
            ranked_ids, scores = _ranked_document_ids(retrieved)
            retrieval_results.append({
                "query": case["query"],
                "answerable": answerable,
                "relevant_document_ids": [
                    document_id
                    for document_id, grade in grades.items()
                    if grade > 0
                ],
                "relevance_grades": grades,
                "retrieved_document_ids": ranked_ids,
                "predicted_no_match": not any(
                    _score_from_distance(item.get("distance")) is not None
                    and _score_from_distance(item.get("distance"))
                    >= MIN_LOCAL_EVIDENCE_SIMILARITY
                    for item in retrieved
                ),
                "top_similarity_scores": scores,
                "latency_ms": latency_ms,
            })

        metrics = retrieval_metrics(retrieval_results, k)
        report = {
            "dataset": dataset.get("name", "unnamed"),
            "schema_version": dataset.get("schema_version", 1),
            "k": k,
            "configuration": {
                "embedding_model": os.getenv(
                    "EMBEDDING_MODEL",
                    "sentence-transformers/all-MiniLM-L6-v2",
                ),
                "chunk_size": getattr(pipeline, "chunk_size", 500),
                "chunk_overlap": getattr(pipeline, "chunk_overlap", 50),
                "no_match_similarity_threshold": MIN_LOCAL_EVIDENCE_SIMILARITY,
                "indexed_chunks": indexed_chunk_count,
                "storage": (
                    "temporary source files and a fresh in-memory index; "
                    "temporary files are removed after the run"
                ),
            },
            **metrics,
        }
        if with_generation:
            report["generation_checks"] = _run_generation_checks(
                pipeline,
                dataset["queries"],
                k,
            )
        return report


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate local semantic retrieval. Generation checks are optional "
            "and use the explicitly configured LLM provider."
        )
    )
    parser.add_argument("--k", type=int, default=3, help="Unique documents to rank (default: 3).")
    parser.add_argument(
        "--dataset",
        type=Path,
        default=DATASET_PATH,
        help="Evaluation JSON file.",
    )
    parser.add_argument(
        "--with-generation",
        action="store_true",
        help=(
            "Also generate answers and report deterministic citation/abstention "
            "checks plus clearly labeled heuristics."
        ),
    )
    args = parser.parse_args(argv)
    if args.k < 1:
        parser.error("--k must be at least 1")
    try:
        dataset = load_dataset(args.dataset)
    except (OSError, ValueError) as exc:
        parser.error(f"Could not load evaluation dataset: {exc}")

    report = evaluate_dataset(
        dataset,
        k=args.k,
        with_generation=args.with_generation,
    )
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
