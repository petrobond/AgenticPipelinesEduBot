from __future__ import annotations

import numpy as np

from app.retrieval.dense import DenseIndex


def test_dense_search_finds_closest_vector() -> None:
    vectors = np.array([[1.0, 0.0], [0.0, 1.0], [0.7, 0.7]], dtype=np.float32)
    index = DenseIndex(["x", "y", "z"], vectors)
    hits = index.search([1.0, 0.0], top_k=2)
    assert hits[0].chunk_id == "x"
    assert hits[0].score > hits[1].score


def test_dense_rejects_wrong_dim() -> None:
    index = DenseIndex(["x"], np.array([[1.0, 0.0]], dtype=np.float32))
    try:
        index.search([1.0, 0.0, 0.0])
    except ValueError:
        return
    raise AssertionError("ValueError expected")
