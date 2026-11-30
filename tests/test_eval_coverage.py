from __future__ import annotations

from types import SimpleNamespace

from app.models import Citation, Hit
from eval.run_eval import (
    _aggregate,
    answer_cluster_coverage,
    build_doc_to_clusters,
    claims_absence_for_eval,
    cluster_coverage,
    diversity_at_k,
    serialize_context,
)


def hit(doc_id: str):
    return SimpleNamespace(doc_id=doc_id)


def test_build_doc_to_clusters_allows_multiple_memberships() -> None:
    mapping = build_doc_to_clusters(
        {"verification": ["a", "b"], "autonomy": ["b", "c"]}
    )
    assert mapping["b"] == {"verification", "autonomy"}


def test_cluster_coverage_at_k() -> None:
    mapping = build_doc_to_clusters({"verification": ["a"], "autonomy": ["b"]})
    hits = [hit("a"), hit("x"), hit("y")]
    assert cluster_coverage(hits, ["verification", "autonomy"], mapping, 5) == 0.5
    assert cluster_coverage(hits + [hit("b")], ["verification", "autonomy"], mapping, 5) == 1.0


def test_diversity_at_k() -> None:
    assert diversity_at_k([hit("a"), hit("a"), hit("b")], 10) == 0.6667
    assert diversity_at_k([], 10) == 0.0


def test_answer_cluster_coverage() -> None:
    mapping = build_doc_to_clusters({"verification": ["a"], "autonomy": ["b"]})
    citations = [Citation(doc_id="a", page=1)]
    assert answer_cluster_coverage(citations, ["verification", "autonomy"], mapping) == 0.5


def test_claims_absence_for_eval() -> None:
    assert claims_absence_for_eval("Тема не обсуждается.")
    assert claims_absence_for_eval("НЕТ_ОТВЕТА")
    assert not claims_absence_for_eval("Прямого ответа нет, однако есть [x].")


def test_aggregate_handles_missing_coverage_keys() -> None:
    rows = [
        {"recall@5": 1.0, "recall@10": 1.0, "mrr": 1.0},
        {
            "recall@5": 0.0,
            "recall@10": 1.0,
            "mrr": 0.5,
            "cluster_coverage@5": 0.5,
            "cluster_coverage@10": 1.0,
            "diversity@10": 0.4,
        },
    ]
    payload = _aggregate(rows)
    assert payload["cluster_coverage@5"] == 0.5
    assert payload["diversity@10"] == 0.4
    assert payload["recall@5"] == 0.5


def test_serialize_context_truncates_and_limits() -> None:
    hits = [
        Hit(
            chunk_id=f"2401.{index:05d}#p1#c0",
            doc_id=f"2401.{index:05d}",
            title="Title",
            page=index,
            section="Section",
            text="x" * 900,
            score=1.0,
        )
        for index in range(16)
    ]
    context = serialize_context(hits)
    assert len(context) == 14
    assert context[0]["doc_id"] == "2401.00000"
    assert context[0]["page"] == 0
    assert len(context[0]["text"]) == 700
    assert serialize_context([]) == []
