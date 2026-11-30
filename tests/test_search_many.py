from __future__ import annotations

from app.models import Chunk
from app.retrieval.bm25 import BM25Index
from app.retrieval.index import SearchIndex


def make_index() -> SearchIndex:
    rows = [
        ("2401.00001", "pipeline repair with lineage and rollback"),
        ("2401.00002", "pipeline repair benchmark for ELT agents"),
        ("2401.00003", "vision transformer for image classification"),
    ]
    chunks = [
        Chunk(
            chunk_id=f"{doc_id}#p1#c0",
            doc_id=doc_id,
            title="T",
            page=1,
            section="",
            text=text,
            text_hash=doc_id,
            corpus_version="test",
        )
        for doc_id, text in rows
    ]
    bm25 = BM25Index.build([chunk.chunk_id for chunk in chunks], [chunk.text for chunk in chunks])
    return SearchIndex(chunks, bm25)


def test_multi_query_returns_both_topics() -> None:
    index = make_index()
    hits = index.search_many(
        ["pipeline repair", "vision transformer"], top_k=5, max_per_doc=1
    )
    doc_ids = {hit.doc_id for hit in hits}
    assert "2401.00001" in doc_ids or "2401.00002" in doc_ids
    assert "2401.00003" in doc_ids


def test_doc_filter_with_multi_query() -> None:
    index = make_index()
    hits = index.search_many(
        ["pipeline repair", "benchmark"], top_k=5, doc_id="2401.00002"
    )
    assert hits
    assert all(hit.doc_id == "2401.00002" for hit in hits)


def test_single_query_matches_hybrid() -> None:
    index = make_index()
    legacy = index.hybrid("pipeline repair", top_k=3)
    modern = index.search_many(["pipeline repair"], top_k=3, max_per_doc=0)
    assert [hit.chunk_id for hit in legacy] == [hit.chunk_id for hit in modern]


def test_primary_prefix_protects_top_result() -> None:
    index = make_index()
    legacy_top = index.hybrid("pipeline repair", top_k=1)[0].chunk_id
    hits = index.search_many(
        ["pipeline repair", "vision transformer"],
        top_k=3,
        max_per_doc=3,
        primary_prefix=1,
    )
    assert hits[0].chunk_id == legacy_top
    assert any(hit.doc_id == "2401.00003" for hit in hits)
