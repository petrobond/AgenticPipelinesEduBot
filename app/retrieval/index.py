from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from app.models import Chunk, Hit
from app.retrieval.bm25 import BM25Index
from app.retrieval.dense import DenseIndex
from app.retrieval.fusion import rrf


class IndexNotBuiltError(RuntimeError):
    """Raised when data/index does not contain a usable index."""


@dataclass(slots=True)
class IndexStats:
    corpus_version: str
    chunks: int
    docs: int
    built_at: str
    embedding_model: str
    dense_vectors: int

    def to_dict(self) -> dict:
        return {
            "corpus_version": self.corpus_version,
            "chunks": self.chunks,
            "docs": self.docs,
            "built_at": self.built_at,
            "embedding_model": self.embedding_model,
            "dense_vectors": self.dense_vectors,
        }


class SearchIndex:
    """BM25 + optional dense index with reciprocal rank fusion."""

    def __init__(
        self,
        chunks: list[Chunk],
        bm25: BM25Index,
        dense: DenseIndex | None = None,
        meta: dict[str, Any] | None = None,
    ) -> None:
        self.chunks = chunks
        self.bm25 = bm25
        self.dense = dense
        self.meta = meta or {}
        self._by_id = {chunk.chunk_id: chunk for chunk in chunks}

    @classmethod
    def load(cls, index_dir: Path) -> SearchIndex:
        meta_path = index_dir / "meta.json"
        chunks_path = index_dir / "chunks.jsonl"
        bm25_path = index_dir / "bm25.json"
        if not meta_path.exists() or not chunks_path.exists() or not bm25_path.exists():
            raise IndexNotBuiltError(
                f"index is not built in {index_dir}: run `python litrag_cli.py build`"
            )
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        chunks = [
            Chunk.from_dict(json.loads(line))
            for line in chunks_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        bm25 = BM25Index.load(bm25_path)
        dense_path = index_dir / "dense.npz"
        dense = DenseIndex.load(dense_path) if dense_path.exists() else None
        return cls(chunks=chunks, bm25=bm25, dense=dense, meta=meta)

    def get_chunk(self, chunk_id: str) -> Chunk | None:
        return self._by_id.get(chunk_id)
    
    def chunk_titles(self) -> dict[str, str]:
        return {chunk.doc_id: chunk.title for chunk in self.chunks}

    def stats(self) -> IndexStats:
        return IndexStats(
            corpus_version=str(self.meta.get("corpus_version", "")),
            chunks=len(self.chunks),
            docs=len({chunk.doc_id for chunk in self.chunks}),
            built_at=str(self.meta.get("built_at", "")),
            embedding_model=str(self.meta.get("embedding_model", "")),
            dense_vectors=int(self.dense.vectors.shape[0]) if self.dense else 0,
        )

    def _to_hits(self, pairs: list[tuple[str, float]], source: str) -> list[Hit]:
        hits: list[Hit] = []
        for chunk_id, score in pairs:
            chunk = self._by_id.get(chunk_id)
            if chunk is None:
                continue
            hits.append(
                Hit(
                    chunk_id=chunk.chunk_id,
                    doc_id=chunk.doc_id,
                    title=chunk.title,
                    page=chunk.page,
                    section=chunk.section,
                    text=chunk.text,
                    score=float(score),
                    source=source,
                )
            )
        return hits

    def bm25_search(self, query: str, top_k: int = 40) -> list[Hit]:
        results = self.bm25.search(query, top_k=top_k)
        return self._to_hits([(hit.chunk_id, hit.score) for hit in results], "bm25")

    def dense_search(self, vector: list[float], top_k: int = 40) -> list[Hit]:
        if self.dense is None:
            return []
        results = self.dense.search(vector, top_k=top_k)
        return self._to_hits([(hit.chunk_id, hit.score) for hit in results], "dense")

    def hybrid(
        self,
        query_en: str,
        query_vector: list[float] | None = None,
        top_k: int = 8,
        bm25_top_k: int = 40,
        dense_top_k: int = 40,
        rrf_k: int = 60,
        doc_id: str | None = None,
    ) -> list[Hit]:
        bm25_ids = [hit.chunk_id for hit in self.bm25.search(query_en, top_k=bm25_top_k)]
        dense_ids = (
            [hit.chunk_id for hit in self.dense.search(query_vector, top_k=dense_top_k)]
            if self.dense is not None and query_vector
            else []
        )
        if doc_id:
            bm25_ids = [cid for cid in bm25_ids if self._by_id[cid].doc_id == doc_id]
            dense_ids = [cid for cid in dense_ids if self._by_id[cid].doc_id == doc_id]
        rankings = [ranking for ranking in (bm25_ids, dense_ids) if ranking]
        if not rankings:
            return []
        source = "hybrid" if len(rankings) > 1 else ("dense" if dense_ids else "bm25")
        return self._to_hits(rrf(rankings, k=rrf_k, top_n=top_k), source)
