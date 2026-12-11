from pathlib import Path
from typing import Any, Dict, List

import pytest

import evaluate_retrieval
from evaluate_retrieval import (
    _ranked_document_ids,
    _validate_dataset,
    evaluate_dataset,
    load_dataset,
    retrieval_metrics,
)


def test_default_evaluation_dataset_validates_expanded_cases():
    dataset = load_dataset()

    document_ids = {document["id"] for document in dataset["documents"]}
    assert dataset["schema_version"] == 2
    assert len(dataset["queries"]) >= 10
    assert all(
        set(case["relevant_document_ids"]).issubset(document_ids)
        for case in dataset["queries"]
    )
    assert any(
        not case.get("answerable", bool(case["relevant_document_ids"]))
        for case in dataset["queries"]
    )
    assert any(case["category"] == "multi-hop" for case in dataset["queries"])
    assert any(len(document["content"]) > 500 for document in dataset["documents"])


def test_dataset_validation_rejects_unknown_relevance_ids():
    with pytest.raises(ValueError, match="unknown document IDs"):
        _validate_dataset({
            "documents": [{"id": "known", "content": "Evidence."}],
            "queries": [{
                "query": "question",
                "relevant_document_ids": ["missing"],
            }],
        })


def test_retrieval_metrics_cover_binary_and_graded_relevance():
    report = retrieval_metrics(
        [
            {
                "query": "graded",
                "answerable": True,
                "relevance_grades": {"strong": 2, "partial": 1, "negative": 0},
                "retrieved_document_ids": ["partial", "strong", "negative"],
                "latency_ms": 4,
            },
            {
                "query": "legacy binary",
                "relevant_document_ids": ["target-a"],
                "retrieved_document_ids": ["target-a", "other"],
                "latency_ms": 12,
            },
        ],
        k=2,
    )

    assert report["query_count"] == 2
    assert report["recall_at_2"] == 1.0
    assert report["mrr_at_2"] == 1.0
    assert report["precision_at_2"] == 0.75
    assert report["hit_rate_at_2"] == 1.0
    graded_ndcg = (1 + 3 / 1.5849625007) / (3 + 1 / 1.5849625007)
    assert report["ndcg_at_2"] == pytest.approx((graded_ndcg + 1) / 2)
    assert report["recall_at_k"] == report["recall_at_2"]
    assert report["cases"][1]["relevance_grades"] == {"target-a": 1}
    assert report["retrieval_latency_ms"]["p50_ms"] == 4
    assert report["retrieval_latency_ms"]["p95_ms"] == 12


def test_k_one_uses_fixed_precision_denominator_and_ndcg_grades():
    report = retrieval_metrics(
        [
            {
                "query": "first",
                "relevant_document_ids": ["high", "low"],
                "relevance_grades": {"high": 2, "low": 1},
                "retrieved_document_ids": ["low"],
            }
        ],
        k=1,
    )

    assert report["recall_at_1"] == 0.5
    assert report["precision_at_1"] == 1.0
    assert report["hit_rate_at_1"] == 1.0
    assert report["ndcg_at_1"] == pytest.approx(1 / 3)
    assert report["mrr_at_1"] == 1.0


def test_unanswerable_queries_measure_no_match_accuracy_and_empty_relevance():
    report = retrieval_metrics(
        [
            {
                "query": "no context",
                "answerable": False,
                "relevant_document_ids": [],
                "retrieved_document_ids": [],
                "predicted_no_match": True,
                "latency_ms": 8,
            },
            {
                "query": "false match",
                "answerable": False,
                "relevant_document_ids": [],
                "relevance_grades": {"distractor": 0},
                "retrieved_document_ids": ["distractor"],
                "predicted_no_match": False,
                "latency_ms": 20,
            },
        ],
        k=3,
    )

    assert report["recall_at_3"] is None
    assert report["precision_at_3"] is None
    assert report["hit_rate_at_3"] is None
    assert report["ndcg_at_3"] is None
    assert report["no_match_accuracy"] == 0.5
    assert report["retrieval_latency_ms"]["p50_ms"] == 8
    assert report["retrieval_latency_ms"]["p95_ms"] == 20


def test_equal_distance_results_keep_stable_rank_and_deduplicate_documents():
    ranked_ids, scores = _ranked_document_ids(
        [
            {
                "metadata": {"eval_document_id": "first"},
                "distance": 0.4,
            },
            {
                "metadata": {"eval_document_id": "second"},
                "distance": 0.4,
            },
            {
                "metadata": {"eval_document_id": "first"},
                "distance": 0.2,
            },
        ]
    )

    assert ranked_ids == ["first", "second"]
    assert scores == pytest.approx([0.8, 0.8])


@pytest.mark.parametrize(
    "result",
    [
        {
            "query": "bad label mismatch",
            "answerable": True,
            "relevant_document_ids": [],
            "retrieved_document_ids": [],
        },
        {
            "query": "bad grade",
            "answerable": True,
            "relevance_grades": {"doc": 3},
            "retrieved_document_ids": [],
        },
    ],
)
def test_metrics_reject_inconsistent_or_invalid_relevance(result):
    with pytest.raises(ValueError):
        retrieval_metrics([result], k=1)


def test_evaluate_dataset_uses_temporary_corpus_and_fresh_pipeline(monkeypatch):
    temp_paths = []

    class FakePipeline:
        chunk_size = 500
        chunk_overlap = 50

        def add_documents(
            self,
            documents: List[Dict[str, Any]],
            replace_existing: bool,
        ) -> int:
            assert replace_existing is True
            assert len(documents) == 2
            for document in documents:
                file_path = Path(document["metadata"]["file_path"])
                assert file_path.exists()
                assert file_path.parent.name == "documents"
                assert document["metadata"]["eval_document_id"]
                temp_paths.append(file_path)
            return 2

        def retrieve(self, query: str, k: int) -> List[Dict[str, Any]]:
            assert k == 2
            ids = ["target", "distractor"] if query == "first question" else [
                "distractor",
                "target",
            ]
            return [
                {
                    "metadata": {"eval_document_id": document_id},
                    "distance": 0.2,
                }
                for document_id in ids
            ]

    monkeypatch.setattr(evaluate_retrieval, "RagPipeline", FakePipeline)
    report = evaluate_dataset(
        {
            "name": "small-test",
            "documents": [
                {"id": "target", "content": "Relevant evidence."},
                {"id": "distractor", "content": "Different evidence."},
            ],
            "queries": [
                {
                    "query": "first question",
                    "relevant_document_ids": ["target"],
                },
                {
                    "query": "second question",
                    "relevant_document_ids": ["target"],
                },
            ],
        },
        k=2,
    )

    assert report["dataset"] == "small-test"
    assert report["recall_at_2"] == 1.0
    assert report["mrr_at_2"] == 0.75
    assert report["configuration"]["indexed_chunks"] == 2
    assert all(not file_path.exists() for file_path in temp_paths)


def test_evaluate_dataset_supports_grade_only_labels(monkeypatch):
    class FakePipeline:
        def add_documents(
            self,
            documents: List[Dict[str, Any]],
            replace_existing: bool,
        ) -> int:
            assert replace_existing is True
            return len(documents)

        def retrieve(self, query: str, k: int) -> List[Dict[str, Any]]:
            assert query == "question"
            assert k == 3
            return [{
                "metadata": {"eval_document_id": "direct"},
                "distance": 0.1,
            }]

    monkeypatch.setattr(evaluate_retrieval, "RagPipeline", FakePipeline)
    report = evaluate_dataset(
        {
            "documents": [{"id": "direct", "content": "Evidence content."}],
            "queries": [{
                "query": "question",
                "answerable": True,
                "relevance_grades": {"direct": 2},
            }],
        },
    )

    assert report["recall_at_3"] == 1.0
    assert report["cases"][0]["relevance_grades"] == {"direct": 2}


def test_generation_checks_keep_deterministic_checks_separate_from_heuristics(monkeypatch):
    class FakePipeline:
        chunk_size = 500
        chunk_overlap = 50

        def add_documents(
            self,
            documents: List[Dict[str, Any]],
            replace_existing: bool,
        ) -> int:
            assert replace_existing is True
            return len(documents)

        def retrieve(self, query: str, k: int) -> List[Dict[str, Any]]:
            assert query == "unanswerable"
            assert k == 3
            return []

        def process_query(
            self,
            query: str,
            k: int,
            allow_external_research: bool,
            allow_model_knowledge: bool,
        ) -> Dict[str, Any]:
            assert query == "unanswerable"
            assert k == 3
            assert allow_external_research is False
            assert allow_model_knowledge is False
            return {
                "response": (
                    "I couldn't support an answer with the available sources. "
                    "[1] https://example.invalid"
                ),
                "context_chunks": [],
                "citations": [],
                "model_used": None,
            }

    monkeypatch.setattr(evaluate_retrieval, "RagPipeline", FakePipeline)
    report = evaluate_dataset(
        {
            "documents": [{"id": "doc", "content": "Evidence."}],
            "queries": [{
                "query": "unanswerable",
                "answerable": False,
                "relevant_document_ids": [],
            }],
        },
        with_generation=True,
    )

    generation = report["generation_checks"]
    assert generation["deterministic"]["no_context_abstention"]["pass_rate"] == 1.0
    assert (
        generation["deterministic"][
            "citation_references_rendered_or_absent_without_context"
        ]["pass_rate"]
        == 1.0
    )
    assert generation["heuristic"]["unanswerable_abstention_phrase_rate"] == 1.0
    assert generation["heuristic"]["inline_url_count"] == 1
    assert generation["heuristic"]["unexpected_citation_marker_count"] == 2
    assert generation["llm_graded"]["status"] == "not_run"
