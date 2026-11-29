from __future__ import annotations

import hashlib
import time
from dataclasses import dataclass

from app.config import Settings
from app.embeddings.base import Embedder
from app.llm.chain import LLMChain
from app.logging import get_logger
from app.models import Citation, Hit
from app.rag.citations import unique_citations, validate_answer
from app.rag.prompts import REFUSAL_TEXT, build_answer_messages, build_context, looks_like_refusal
from app.rag.translate import QueryTranslator
from app.retrieval.index import IndexStats, SearchIndex
from app.storage.s3 import S3Store
from app.storage.usage import UsageLog

log = get_logger(__name__)


@dataclass(slots=True)
class SearchResult:
    hits: list[Hit]
    query_en: str
    translated: bool
    took_ms: int


@dataclass(slots=True)
class Answer:
    answer: str
    citations: list[Citation]
    sources: list[dict]
    hits: list[Hit]
    refused: bool
    model: str
    tokens_in: int
    tokens_out: int
    latency_ms: int
    query_en: str
    citation_invalid: int

    @property
    def citation_validity(self) -> float:
        total = len(self.citations) + self.citation_invalid
        return round(len(self.citations) / total, 3) if total else 0.0


class RAGService:
    """Translate -> hybrid retrieval -> grounded answer -> citation validation."""

    def __init__(
        self,
        settings: Settings,
        index: SearchIndex,
        llm: LLMChain,
        embedder: Embedder | None = None,
        s3: S3Store | None = None,
        usage: UsageLog | None = None,
        translator: QueryTranslator | None = None,
    ) -> None:
        self.settings = settings
        self.index = index
        self.llm = llm
        self.embedder = embedder
        self.s3 = s3
        self.usage = usage
        self.translator = translator or QueryTranslator(llm, settings.translation_cache_file)

    async def search(
        self,
        query: str,
        top_k: int | None = None,
        doc_id: str | None = None,
        translate: bool = True,
    ) -> SearchResult:
        query = query.strip()
        if not query:
            raise ValueError("query must not be empty")
        started = time.perf_counter()
        query_en, translated = (query, False)
        if translate:
            query_en, translated = await self.translator.to_english(query)
        vector: list[float] | None = None
        if self.embedder is not None:
            try:
                vector = await self.embedder.aembed_query(query_en)
            except Exception as exc:  # noqa: BLE001 - dense is an optional signal
                log.warning("dense_query_failed", error=str(exc)[:200])
        limit = min(top_k or self.settings.retrieval_top_k, self.settings.max_top_k)
        hits = self.index.hybrid(
            query_en=query_en,
            query_vector=vector,
            top_k=limit,
            bm25_top_k=self.settings.bm25_top_k,
            dense_top_k=self.settings.dense_top_k,
            rrf_k=self.settings.rrf_k,
            doc_id=doc_id,
        )
        return SearchResult(
            hits=hits,
            query_en=query_en,
            translated=translated,
            took_ms=int((time.perf_counter() - started) * 1000),
        )

    async def ask(
        self, question: str, top_k: int | None = None, user_id: int | None = None
    ) -> Answer:
        started = time.perf_counter()
        result = await self.search(question, top_k=top_k)
        hits = result.hits
        refused = False
        answer_text = ""
        citations: list[Citation] = []
        invalid = 0
        model = ""
        tokens_in = 0
        tokens_out = 0

        if not hits or (self.settings.min_rrf_score > 0 and hits[0].score < self.settings.min_rrf_score):
            refused = True
            answer_text = REFUSAL_TEXT
        else:
            context_hits = hits[: self.settings.context_max_chunks]
            messages = build_answer_messages(question, build_context(context_hits, self.settings.context_max_chars))
            response = await self.llm.chat(
                messages,
                max_tokens=self.settings.answer_max_tokens,
                temperature=self.settings.llm_temperature,
            )
            model = response.model
            tokens_in = response.tokens_in
            tokens_out = response.tokens_out
            if looks_like_refusal(response.content):
                refused = True
                answer_text = REFUSAL_TEXT
            else:
                answer_text, citations, invalid_citations = validate_answer(
                    response.content, context_hits
                )
                invalid = len(invalid_citations)
                if not answer_text.strip():
                    refused = True
                    answer_text = REFUSAL_TEXT

        sources = self._sources(citations, hits)
        latency_ms = int((time.perf_counter() - started) * 1000)
        answer = Answer(
            answer=answer_text,
            citations=citations,
            sources=sources,
            hits=hits,
            refused=refused,
            model=model,
            tokens_in=tokens_in,
            tokens_out=tokens_out,
            latency_ms=latency_ms,
            query_en=result.query_en,
            citation_invalid=invalid,
        )
        if self.usage is not None:
            self.usage.log(
                kind="ask",
                user_id=user_id,
                refused=refused,
                latency_ms=latency_ms,
                tokens_in=tokens_in,
                tokens_out=tokens_out,
                model=model,
                citation_invalid=invalid,
                citations=len(citations),
                top_doc=hits[0].doc_id if hits else "",
                top_page=hits[0].page if hits else 0,
                question_hash=hashlib.sha256(question.encode("utf-8")).hexdigest()[:16],
            )
        return answer

    def _sources(self, citations: list[Citation], hits: list[Hit]) -> list[dict]:
        titles = {hit.doc_id: hit.title for hit in hits}
        sources: list[dict] = []
        for citation in unique_citations(citations):
            sources.append(
                {
                    "doc_id": citation.doc_id,
                    "page": citation.page,
                    "label": citation.label,
                    "title": titles.get(citation.doc_id, ""),
                    "url": self.s3.url_for(citation.doc_id, citation.page) if self.s3 else "",
                }
            )
        return sources

    def paper(self, doc_id: str, page: int = 0) -> dict:
        title = self.index.chunk_titles().get(doc_id, "")
        return {
            "doc_id": doc_id,
            "title": title,
            "page": page,
            "url": self.s3.url_for(doc_id, page) if self.s3 else "",
            "s3_enabled": bool(self.s3 and self.s3.enabled),
        }

    def stats(self) -> dict:
        payload = self.index.stats().to_dict()
        payload["usage"] = self.usage.stats() if self.usage else {}
        payload["embedding_provider"] = self.settings.embedding_provider
        return payload

    def index_stats(self) -> IndexStats:
        return self.index.stats()
