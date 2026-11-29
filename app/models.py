from __future__ import annotations

import hashlib
from dataclasses import asdict, dataclass


def normalize_text(text: str) -> str:
    return " ".join(text.split())


def text_hash(text: str) -> str:
    return "sha256:" + hashlib.sha256(normalize_text(text).encode("utf-8")).hexdigest()


@dataclass(slots=True)
class Chunk:
    """A page-anchored piece of a paper (schema adapted from gostrag)."""

    chunk_id: str
    doc_id: str
    title: str
    page: int
    section: str
    text: str
    text_hash: str
    corpus_version: str

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, row: dict) -> Chunk:
        return cls(
            chunk_id=str(row["chunk_id"]),
            doc_id=str(row["doc_id"]),
            title=str(row.get("title", "")),
            page=int(row["page"]),
            section=str(row.get("section", "")),
            text=str(row["text"]),
            text_hash=str(row.get("text_hash", "")),
            corpus_version=str(row.get("corpus_version", "")),
        )


@dataclass(slots=True)
class Hit:
    chunk_id: str
    doc_id: str
    title: str
    page: int
    section: str
    text: str
    score: float
    source: str = "hybrid"

    def snippet(self, width: int = 320) -> str:
        flat = normalize_text(self.text)
        if len(flat) <= width:
            return flat
        return flat[: width - 1].rsplit(" ", 1)[0] + "…"

    def to_dict(self) -> dict:
        return {
            "chunk_id": self.chunk_id,
            "doc_id": self.doc_id,
            "title": self.title,
            "page": self.page,
            "section": self.section,
            "snippet": self.snippet(),
            "score": round(float(self.score), 6),
            "source": self.source,
        }


@dataclass(slots=True)
class Citation:
    doc_id: str
    page: int

    @property
    def label(self) -> str:
        return f"arXiv:{self.doc_id} p.{self.page}"

    def to_dict(self) -> dict:
        return {"doc_id": self.doc_id, "page": self.page, "label": self.label}
