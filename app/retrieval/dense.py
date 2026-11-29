from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass(slots=True)
class DenseHit:
    chunk_id: str
    score: float
    index: int


def normalize_rows(matrix: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return (matrix / norms).astype(np.float32)


class DenseIndex:
    """Brute-force cosine search over a normalized matrix (no Qdrant needed)."""

    def __init__(self, chunk_ids: list[str], vectors: np.ndarray) -> None:
        if vectors.ndim != 2:
            raise ValueError("vectors must be a 2-D matrix")
        if len(chunk_ids) != vectors.shape[0]:
            raise ValueError("chunk_ids and vectors length mismatch")
        self.chunk_ids = chunk_ids
        self.vectors = normalize_rows(vectors)

    @property
    def dim(self) -> int:
        return int(self.vectors.shape[1]) if self.vectors.size else 0

    def search(self, vector: Sequence[float], top_k: int = 20) -> list[DenseHit]:
        if not self.chunk_ids:
            return []
        query = np.asarray(vector, dtype=np.float32).reshape(-1)
        if query.shape[0] != self.dim:
            raise ValueError(f"query dim {query.shape[0]} != index dim {self.dim}")
        norm = float(np.linalg.norm(query))
        if norm == 0:
            return []
        scores = self.vectors @ (query / norm)
        top_k = min(top_k, scores.shape[0])
        best = np.argpartition(-scores, top_k - 1)[:top_k]
        best = best[np.argsort(-scores[best])]
        return [
            DenseHit(chunk_id=self.chunk_ids[index], score=float(scores[index]), index=int(index))
            for index in best
        ]

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".npz.tmp")
        with tmp.open("wb") as fh:
            np.savez_compressed(fh, chunk_ids=np.asarray(self.chunk_ids), vectors=self.vectors)
        tmp.replace(path)

    @classmethod
    def load(cls, path: Path) -> DenseIndex:
        with np.load(path) as data:
            return cls(
                chunk_ids=[str(item) for item in data["chunk_ids"]],
                vectors=np.asarray(data["vectors"], dtype=np.float32),
            )
