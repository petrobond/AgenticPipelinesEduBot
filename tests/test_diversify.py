from __future__ import annotations

from app.models import Chunk
from app.retrieval.bm25 import BM25Index
from app.retrieval.index import SearchIndex


def make_index(docs: dict[str, list[str]]) -> SearchIndex:
    chunks: list[Chunk] = []
    for doc_id, texts in docs.items():
        for page, text in enumerate(texts, start=1):
            chunks.append(
                Chunk(
                    chunk_id=f"{doc_id}#p{page}#c0",
                    doc_id=doc_id,
                    title="Title",
                    page=page,
                    section="",
                    text=text,
                    text_hash=f"h-{doc_id}-{page}",
                    corpus_version="test",
                )
            )
    bm25 = BM25Index.build([chunk.chunk_id for chunk in chunks], [chunk.text for chunk in chunks])
    return SearchIndex(chunks, bm25)


def test_cap_per_document() -> None:
    index = make_index(
        {
            "2401.00001": ["pipeline repair agent"] * 6,
            "2401.00002": ["pipeline repair benchmark"] * 2,
            "2401.00003": ["pipeline repair lineage"] * 2,
        }
    )
    pairs = [(chunk.chunk_id, 1.0) for chunk in index.chunks]
    selected = index._diversify(pairs, limit=7, max_per_doc=3)
    counts: dict[str, int] = {}
    for chunk_id, _ in selected:
        doc_id = index.get_chunk(chunk_id).doc_id
        counts[doc_id] = counts.get(doc_id, 0) + 1
    assert counts["2401.00001"] == 3
    assert len(selected) == 7
    assert len(counts) >= 3


def test_cap_is_relaxed_when_not_enough_documents() -> None:
    index = make_index({"2401.00001": ["pipeline repair"] * 5})
    pairs = [(chunk.chunk_id, 1.0) for chunk in index.chunks]
    selected = index._diversify(pairs, limit=4, max_per_doc=2)
    assert len(selected) == 4
    assert all(chunk_id.startswith("2401.00001") for chunk_id, _ in selected)



def test_cap_relaxes_to_fill_the_limit() -> None:
    index = make_index(
        {
            "2401.00001": ["pipeline repair agent"] * 6,
            "2401.00002": ["pipeline repair benchmark"] * 2,
            "2401.00003": ["pipeline repair lineage"] * 2,
        }
    )
    pairs = [(chunk.chunk_id, 1.0) for chunk in index.chunks]
    selected = index._diversify(pairs, limit=8, max_per_doc=3)
    counts: dict[str, int] = {}
    for chunk_id, _ in selected:
        doc_id = index.get_chunk(chunk_id).doc_id
        counts[doc_id] = counts.get(doc_id, 0) + 1
    assert len(selected) == 8
    assert counts["2401.00001"] == 4
