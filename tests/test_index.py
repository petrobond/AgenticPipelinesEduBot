from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from app.models import Chunk
from app.retrieval.bm25 import BM25Index
from app.retrieval.dense import DenseIndex
from app.retrieval.index import IndexNotBuiltError, SearchIndex


def make_chunk(doc_id: str, page: int, text: str) -> Chunk:
    return Chunk(
        chunk_id=f"{doc_id}#p{page}#c0",
        doc_id=doc_id,
        title="Title",
        page=page,
        section="1. Introduction",
        text=text,
        text_hash=f"sha256:{doc_id}-{page}",
        corpus_version="test-r1",
    )


def write_index(path: Path, chunks: list[Chunk], with_dense: bool = False) -> None:
    path.mkdir(parents=True, exist_ok=True)
    (path / "chunks.jsonl").write_text(
        "\n".join(json.dumps(chunk.to_dict()) for chunk in chunks) + "\n", encoding="utf-8"
    )
    BM25Index.build(
        [chunk.chunk_id for chunk in chunks], [chunk.text for chunk in chunks]
    ).save(path / "bm25.json")
    if with_dense:
        DenseIndex(
            [chunk.chunk_id for chunk in chunks],
            np.array([[1.0, 0.0], [0.0, 1.0]][: len(chunks)], dtype=np.float32),
        ).save(path / "dense.npz")
    (path / "meta.json").write_text(
        json.dumps(
            {
                "corpus_version": "test-r1",
                "built_at": "2026-12-01T00:00:00+00:00",
                "embedding_model": "test" if with_dense else "",
            }
        ),
        encoding="utf-8",
    )


def test_load_and_bm25_search(tmp_path: Path) -> None:
    chunks = [
        make_chunk("2401.00001", 1, "agent repairs data pipeline failures"),
        make_chunk("2401.00002", 2, "vision transformer for image classification"),
    ]
    write_index(tmp_path, chunks)
    index = SearchIndex.load(tmp_path)
    hits = index.hybrid("pipeline repair agent", top_k=2)
    assert hits
    assert hits[0].doc_id == "2401.00001"
    assert hits[0].source == "bm25"
    assert index.stats().docs == 2


def test_hybrid_uses_dense(tmp_path: Path) -> None:
    chunks = [
        make_chunk("2401.00001", 1, "agent repairs data pipeline failures"),
        make_chunk("2401.00002", 2, "vision transformer for image classification"),
    ]
    write_index(tmp_path, chunks, with_dense=True)
    index = SearchIndex.load(tmp_path)
    hits = index.hybrid("unrelated query", query_vector=[0.0, 1.0], top_k=2)
    assert hits
    assert hits[0].doc_id == "2401.00002"
    assert hits[0].source == "dense"


def test_missing_index_raises(tmp_path: Path) -> None:
    try:
        SearchIndex.load(tmp_path)
    except IndexNotBuiltError:
        return
    raise AssertionError("IndexNotBuiltError expected")


def test_doc_filter(tmp_path: Path) -> None:
    chunks = [
        make_chunk("2401.00001", 1, "pipeline repair with agents"),
        make_chunk("2401.00002", 2, "pipeline repair benchmark"),
    ]
    write_index(tmp_path, chunks)
    index = SearchIndex.load(tmp_path)
    hits = index.hybrid("pipeline repair", top_k=5, doc_id="2401.00002")
    assert hits
    assert all(hit.doc_id == "2401.00002" for hit in hits)


def test_documents_aggregates_chunks(tmp_path: Path) -> None:
    chunks = [
        make_chunk("2401.00002", 2, "second paper"),
        make_chunk("2401.00001", 1, "first page"),
        make_chunk("2401.00001", 3, "third page"),
    ]
    chunks[0].title = "Paper B"
    chunks[1].title = ""
    chunks[2].title = "Paper A"
    write_index(tmp_path, chunks)
    docs = SearchIndex.load(tmp_path).documents()
    assert [doc.doc_id for doc in docs] == ["2401.00001", "2401.00002"]
    assert docs[0].title == "Paper A"
    assert docs[0].chunks == 2
    assert docs[0].pages == 3
    assert docs[1].title == "Paper B"
    assert docs[1].chunks == 1
    assert docs[1].pages == 2
