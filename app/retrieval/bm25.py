from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from rank_bm25 import BM25Okapi

from app.retrieval.text import tokenize


@dataclass(slots=True)
class BM25Hit:
    chunk_id: str
    score: float
    index: int


class BM25Index:
    """BM25 over chunk texts.

    Adapted from gostrag/app/retrieval/bm25.py: the public API (BM25Hit, search,
    save/load) is preserved, the tokenizer follows the English corpus spec and
    persistence is JSON instead of pickle.
    """

    def __init__(
        self,
        chunk_ids: list[str],
        tokenized: list[list[str]],
        k1: float = 1.5,
        b: float = 0.75,
    ) -> None:
        self.chunk_ids = chunk_ids
        self.k1 = k1
        self.b = b
        self._tokenized = tokenized
        self._bm25 = BM25Okapi(tokenized, k1=k1, b=b) if tokenized else None

    @classmethod
    def build(
        cls, chunk_ids: list[str], texts: list[str], k1: float = 1.5, b: float = 0.75
    ) -> BM25Index:
        return cls(chunk_ids, [tokenize(text) for text in texts], k1=k1, b=b)

    def search(self, query: str, top_k: int = 20) -> list[BM25Hit]:
        tokens = tokenize(query)
        if not tokens or self._bm25 is None:
            return []
        scores = self._bm25.get_scores(tokens)
        ranked = sorted(enumerate(scores), key=lambda item: item[1], reverse=True)[:top_k]
        query_tokens = set(tokens)
        hits: list[BM25Hit] = []
        for index, score in ranked:
            if score <= 0 and not query_tokens.intersection(self._tokenized[index]):
                continue
            hits.append(BM25Hit(chunk_id=self.chunk_ids[index], score=float(score), index=index))
        return hits

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "k1": self.k1,
            "b": self.b,
            "chunk_ids": self.chunk_ids,
            "tokens": self._tokenized,
        }
        tmp = path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        tmp.replace(path)

    @classmethod
    def load(cls, path: Path) -> BM25Index:
        payload = json.loads(path.read_text(encoding="utf-8"))
        return cls(
            chunk_ids=list(payload["chunk_ids"]),
            tokenized=[list(row) for row in payload["tokens"]],
            k1=float(payload.get("k1", 1.5)),
            b=float(payload.get("b", 0.75)),
        )
