from __future__ import annotations

from pathlib import Path

from app.retrieval.bm25 import BM25Index


def test_bm25_ranks_relevant_chunk_first() -> None:
    texts = [
        "data pipeline failure detection with lineage graphs",
        "reinforcement learning for robotics control",
        "automatic repair of ETL jobs using schema contracts",
    ]
    index = BM25Index.build(["a", "b", "c"], texts)
    hits = index.search("ETL repair schema", top_k=3)
    assert hits
    assert hits[0].chunk_id == "c"


def test_bm25_roundtrip(tmp_path: Path) -> None:
    index = BM25Index.build(["a", "b"], ["pipeline agents", "vision transformers"])
    path = tmp_path / "bm25.json"
    index.save(path)
    loaded = BM25Index.load(path)
    assert loaded.chunk_ids == ["a", "b"]
    assert loaded.search("agents", top_k=1)[0].chunk_id == "a"


def test_bm25_empty_query() -> None:
    index = BM25Index.build(["a"], ["pipeline"])
    assert index.search("the and of", top_k=5) == []
