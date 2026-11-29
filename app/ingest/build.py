from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from app.config import Settings
from app.embeddings.factory import get_embedder
from app.ingest.chunk import chunk_pages
from app.ingest.fetch import load_ids, read_manifest, write_manifest
from app.ingest.pages import extract_pages
from app.logging import get_logger
from app.models import Chunk
from app.retrieval.bm25 import BM25Index
from app.retrieval.dense import DenseIndex

log = get_logger(__name__)


@dataclass(slots=True)
class BuildResult:
    corpus_version: str
    docs: int
    chunks: int
    dense: int
    skipped: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "corpus_version": self.corpus_version,
            "docs": self.docs,
            "chunks": self.chunks,
            "dense": self.dense,
            "skipped": self.skipped,
        }


def next_corpus_version(index_dir: Path) -> str:
    today = datetime.now(UTC).strftime("%Y.%m.%d")
    meta_path = index_dir / "meta.json"
    if meta_path.exists():
        try:
            previous = str(json.loads(meta_path.read_text(encoding="utf-8")).get("corpus_version", ""))
        except json.JSONDecodeError:
            previous = ""
        if previous.startswith(f"{today}-r"):
            try:
                return f"{today}-r{int(previous.rsplit('-r', 1)[1]) + 1}"
            except (ValueError, IndexError):
                pass
    return f"{today}-r1"


def _write_chunks(path: Path, chunks: list[Chunk]) -> None:
    tmp = path.with_suffix(".jsonl.tmp")
    with tmp.open("w", encoding="utf-8") as fh:
        for chunk in chunks:
            fh.write(json.dumps(chunk.to_dict(), ensure_ascii=False) + "\n")
    tmp.replace(path)


def build_index(
    settings: Settings, dense: bool = True, version: str | None = None
) -> BuildResult:
    ids = load_ids(settings.ids_path)
    manifest = read_manifest(settings.index_path)
    papers = manifest.setdefault("papers", {})
    corpus_version = version or settings.corpus_version or next_corpus_version(settings.index_path)

    chunks: list[Chunk] = []
    seen: set[str] = set()
    skipped: list[str] = []
    docs = 0
    for doc_id in ids:
        pdf_path = settings.source_path / f"{doc_id}.pdf"
        if not pdf_path.exists():
            skipped.append(doc_id)
            continue
        pages = extract_pages(pdf_path)
        title = str(papers.get(doc_id, {}).get("title", ""))
        doc_chunks = chunk_pages(
            doc_id=doc_id,
            title=title,
            pages=pages,
            size=settings.chunk_size,
            overlap=settings.chunk_overlap,
            corpus_version=corpus_version,
            seen_hashes=seen,
        )
        chunks.extend(doc_chunks)
        docs += 1
        log.info(
            "doc_chunked",
            doc_id=doc_id,
            pages=len(pages),
            chunks=len(doc_chunks),
            position=docs,
            total=len(ids),
        )

    if not chunks:
        raise RuntimeError("no chunks produced: run `python litrag_cli.py fetch` first")

    settings.index_path.mkdir(parents=True, exist_ok=True)
    _write_chunks(settings.index_path / "chunks.jsonl", chunks)

    bm25 = BM25Index.build([chunk.chunk_id for chunk in chunks], [chunk.text for chunk in chunks])
    bm25.save(settings.index_path / "bm25.json")

    dense_count = 0
    embedding_model = ""
    embedding_dim = 0
    if dense:
        try:
            embedder = get_embedder(settings)
        except (RuntimeError, ValueError) as exc:
            log.warning("dense_disabled", error=str(exc)[:200])
            embedder = None
        if embedder is not None:
            log.info("dense_started", chunks=len(chunks), model=getattr(embedder, "model", ""))
            vectors = embedder.embed_documents([chunk.text for chunk in chunks])
            matrix = np.asarray(vectors, dtype=np.float32)
            if matrix.ndim != 2 or matrix.shape[0] != len(chunks):
                raise RuntimeError(f"unexpected embedding matrix shape: {matrix.shape}")
            DenseIndex([chunk.chunk_id for chunk in chunks], matrix).save(
                settings.index_path / "dense.npz"
            )
            dense_count = int(matrix.shape[0])
            embedding_dim = int(matrix.shape[1])
            embedding_model = str(getattr(embedder, "model", ""))
            log.info("dense_saved", vectors=dense_count, dim=embedding_dim)

    meta = {
        "corpus_version": corpus_version,
        "built_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "docs": docs,
        "chunks": len(chunks),
        "skipped": skipped,
        "chunk_size": settings.chunk_size,
        "chunk_overlap": settings.chunk_overlap,
        "embedding_model": embedding_model,
        "embedding_dim": embedding_dim,
        "dense_vectors": dense_count,
        "bm25": {"k1": 1.5, "b": 0.75},
    }
    meta_path = settings.index_path / "meta.json"
    tmp = meta_path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(meta_path)

    manifest["corpus_version"] = corpus_version
    write_manifest(settings.index_path, manifest)
    return BuildResult(
        corpus_version=corpus_version,
        docs=docs,
        chunks=len(chunks),
        dense=dense_count,
        skipped=skipped,
    )
