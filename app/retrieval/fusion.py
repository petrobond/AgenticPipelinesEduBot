from __future__ import annotations


def rrf(
    rankings: list[list[str]],
    k: int = 60,
    top_n: int = 10,
    weights: list[float] | None = None,
) -> list[tuple[str, float]]:
    """Reciprocal Rank Fusion over several ranked lists of chunk ids (from gostrag).

    `weights` are aligned with `rankings`; default weight is 1.0. This keeps the
    original behaviour for single/equal-weight callers.
    """
    if weights is not None and len(weights) != len(rankings):
        raise ValueError("weights length must match rankings length")
    scores: dict[str, float] = {}
    for index, ranking in enumerate(rankings):
        weight = weights[index] if weights is not None else 1.0
        for rank, chunk_id in enumerate(ranking, start=1):
            scores[chunk_id] = scores.get(chunk_id, 0.0) + weight / (k + rank)
    return sorted(scores.items(), key=lambda item: item[1], reverse=True)[:top_n]
