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


@dataclass(slots=True)
class DocumentInfo:
    doc_id: str
    title: str
    chunks: int
    pages: int

    def to_dict(self) -> dict:
        return {
            "doc_id": self.doc_id,
            "title": self.title,
            "chunks": self.chunks,
            "pages": self.pages,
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

    def documents(self) -> list[DocumentInfo]:
        """Aggregate indexed chunks by paper, sorted by doc_id."""
        stats: dict[str, dict] = {}
        for chunk in self.chunks:
            item = stats.setdefault(
                chunk.doc_id, {"title": chunk.title, "chunks": 0, "pages": 0}
            )
            item["chunks"] += 1
            item["pages"] = max(item["pages"], chunk.page)
            if not item["title"] and chunk.title:
                item["title"] = chunk.title
        return [
            DocumentInfo(
                doc_id=doc_id,
                title=str(item["title"]).strip() or f"arXiv:{doc_id}",
                chunks=int(item["chunks"]),
                pages=int(item["pages"]),
            )
            for doc_id, item in sorted(stats.items())
        ]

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

    def _filter_ids(self, chunk_ids: list[str], doc_id: str | None) -> list[str]:
        if not doc_id:
            return chunk_ids
        return [
            chunk_id
            for chunk_id in chunk_ids
            if self._by_id.get(chunk_id) is not None
            and self._by_id[chunk_id].doc_id == doc_id
        ]

    def _diversify(
        self,
        pairs: list[tuple[str, float]],
        limit: int,
        max_per_doc: int,
    ) -> list[tuple[str, float]]:
        """Greedy selection with a cap per paper; relaxes the cap to fill the limit."""
        if limit <= 0:
            return []
        if max_per_doc <= 0:
            return pairs[:limit]
        selected: list[tuple[str, float]] = []
        selected_ids: set[str] = set()
        per_doc: dict[str, int] = {}
        for chunk_id, score in pairs:
            chunk = self._by_id.get(chunk_id)
            if chunk is None or chunk_id in selected_ids:
                continue
            if per_doc.get(chunk.doc_id, 0) >= max_per_doc:
                continue
            selected.append((chunk_id, score))
            selected_ids.add(chunk_id)
            per_doc[chunk.doc_id] = per_doc.get(chunk.doc_id, 0) + 1
            if len(selected) >= limit:
                return selected
        for chunk_id, score in pairs:
            if len(selected) >= limit:
                break
            if chunk_id in selected_ids:
                continue
            selected.append((chunk_id, score))
            selected_ids.add(chunk_id)
        return selected

    def search_many(
        self,
        queries: list[str],
        vectors: list[list[float] | None] | None = None,
        top_k: int = 14,
        bm25_top_k: int = 40,
        dense_top_k: int = 40,
        rrf_k: int = 60,
        weights: list[float] | None = None,
        doc_id: str | None = None,
        max_per_doc: int = 3,
        primary_prefix: int = 0,
    ) -> list[Hit]:
        """BM25+dense per query, weighted RRF, protected primary top, diversification."""
        cleaned = [query.strip() for query in queries if query and query.strip()]
        if not cleaned:
            return []
        rankings: list[list[str]] = []
        ranking_weights: list[float] = []
        per_query: list[list[list[str]]] = []
        used_dense = False
        used_bm25 = False
        for index, query in enumerate(cleaned):
            weight = weights[index] if weights and index < len(weights) else 1.0
            local: list[list[str]] = []
            bm25_ids = self._filter_ids(
                [hit.chunk_id for hit in self.bm25.search(query, top_k=bm25_top_k)], doc_id
            )
            if bm25_ids:
                local.append(bm25_ids)
                used_bm25 = True
            vector = vectors[index] if vectors and index < len(vectors) else None
            if self.dense is not None and vector:
                dense_ids = self._filter_ids(
                    [hit.chunk_id for hit in self.dense.search(vector, top_k=dense_top_k)],
                    doc_id,
                )
                if dense_ids:
                    local.append(dense_ids)
                    used_dense = True
            per_query.append(local)
            for ranking in local:
                rankings.append(ranking)
                ranking_weights.append(weight)
        if not rankings:
            return []
        fused = rrf(
            rankings,
            k=rrf_k,
            top_n=max(top_k * 3, 30),
            weights=ranking_weights,
        )
        ordered = fused
        if len(cleaned) > 1 and primary_prefix > 0 and per_query and per_query[0]:
            primary_fused = rrf(per_query[0], k=rrf_k, top_n=primary_prefix)
            prefix_ids = {chunk_id for chunk_id, _ in primary_fused}
            ordered = primary_fused + [pair for pair in fused if pair[0] not in prefix_ids]
        selected = self._diversify(ordered, top_k, max_per_doc)
        if used_dense and used_bm25:
            source = "hybrid"
        elif used_dense:
            source = "dense"
        else:
            source = "bm25"
        return self._to_hits(selected, source)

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
        """Single-query compatibility wrapper (no per-document cap)."""
        return self.search_many(
            [query_en],
            [query_vector],
            top_k=top_k,
            bm25_top_k=bm25_top_k,
            dense_top_k=dense_top_k,
            rrf_k=rrf_k,
            doc_id=doc_id,
            max_per_doc=0,
        )
