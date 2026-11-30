from __future__ import annotations

import pytest

from app.retrieval.fusion import rrf


def test_default_weights_match_unweighted_behaviour() -> None:
    rankings = [["a", "b"], ["b", "c"]]
    assert rrf(rankings, k=60, top_n=3) == rrf(rankings, k=60, top_n=3, weights=[1.0, 1.0])


def test_weights_can_promote_primary_query() -> None:
    rankings = [["a"], ["b"]]
    assert rrf(rankings, k=60, top_n=2, weights=[2.0, 0.5])[0][0] == "a"
    assert rrf(rankings, k=60, top_n=2, weights=[0.5, 2.0])[0][0] == "b"


def test_weight_length_mismatch_raises() -> None:
    with pytest.raises(ValueError):
        rrf([["a"], ["b"]], weights=[1.0])
