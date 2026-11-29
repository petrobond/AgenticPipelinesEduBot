from __future__ import annotations

from app.retrieval.fusion import rrf


def test_rrf_prefers_documents_ranked_by_both_lists() -> None:
    fused = rrf([["a", "b"], ["b", "c"]], k=60, top_n=3)
    assert fused[0][0] == "b"
    assert fused[0][1] > fused[-1][1]


def test_rrf_empty() -> None:
    assert rrf([], k=60, top_n=5) == []
