from __future__ import annotations

import hashlib
import time
from dataclasses import dataclass, field
from pathlib import Path

from app.config import Settings
from app.embeddings.base import Embedder
from app.llm.chain import LLMChain
from app.logging import get_logger
from app.models import Citation, Hit
from app.rag.absence import build_probe_query, claims_absence, is_pure_absence, sanitize_absence
from app.rag.citations import unique_citations, validate_answer
from app.rag.papers import KeyPaperCatalog, build_paper_catalog
from app.rag.planner import QueryPlanner
from app.rag.prompts import REFUSAL_TEXT, build_answer_messages, build_context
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
    queries: list[str] = field(default_factory=list)
    plan_source: str = "single"
    query_vector: list[float] | None = None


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
    queries: list[str] = field(default_factory=list)
    plan_source: str = "single"
    query_vector: list[float] | None = None
    absence_retried: bool = False
    context_docs: int = 0
    context_hits: list[Hit] = field(default_factory=list)

    @property
    def citation_validity(self) -> float:
        total = len(self.citations) + self.citation_invalid
        return round(len(self.citations) / total, 3) if total else 0.0


def _dedupe_hits(hits: list[Hit]) -> list[Hit]:
    seen: set[str] = set()
    result: list[Hit] = []
    for hit in hits:
        if hit.chunk_id in seen:
            continue
        seen.add(hit.chunk_id)
        result.append(hit)
    return result


class RAGService:
    """Translate -> plan -> hybrid retrieval -> grounded answer -> citation checks."""

    def __init__(
        self,
        settings: Settings,
        index: SearchIndex,
        llm: LLMChain,
        embedder: Embedder | None = None,
        s3: S3Store | None = None,
        usage: UsageLog | None = None,
        translator: QueryTranslator | None = None,
        planner: QueryPlanner | None = None,
        key_catalog: KeyPaperCatalog | None = None,
    ) -> None:
        self.settings = settings
        self.index = index
        self.llm = llm
        self.embedder = embedder
        self.s3 = s3
        self.usage = usage
        self.translator = translator or QueryTranslator(llm, settings.translation_cache_file)
        self.planner = planner or QueryPlanner(llm, settings)
        if key_catalog is None and settings.key_papers_enabled:
            key_catalog = KeyPaperCatalog.load(Path(settings.key_papers_path))
        self.key_catalog = key_catalog or KeyPaperCatalog()

    async def _embed_queries(self, queries: list[str]) -> list[list[float]] | None:
        if self.embedder is None:
            return None
        try:
            return await self.embedder.aembed_documents(queries)
        except Exception as exc:  # noqa: BLE001 - dense is an optional signal
            log.warning("dense_query_failed", error=str(exc)[:200])
            return None

    async def search(
        self,
        query: str,
        top_k: int | None = None,
        doc_id: str | None = None,
        translate: bool = True,
        plan_question: str | None = None,
    ) -> SearchResult:
        query = query.strip()
        if not query:
            raise ValueError("query must not be empty")
        started = time.perf_counter()
        query_en, translated = (query, False)
        if translate:
            query_en, translated = await self.translator.to_english(query)
        plan = await self.planner.plan(plan_question or query, query_en)
        vectors = await self._embed_queries(plan.queries)
        limit = min(top_k or self.settings.retrieval_top_k, self.settings.max_top_k)
        hits = self.index.search_many(
            plan.queries,
            vectors,
            top_k=limit,
            bm25_top_k=self.settings.bm25_top_k,
            dense_top_k=self.settings.dense_top_k,
            rrf_k=self.settings.rrf_k,
            weights=plan.weights or self.settings.multi_query_weights_list,
            doc_id=doc_id,
            max_per_doc=(
                plan.max_per_doc
                if plan.max_per_doc is not None
                else self.settings.max_chunks_per_doc
            ),
            primary_prefix=(
                plan.primary_prefix
                if plan.primary_prefix is not None
                else self.settings.multi_query_primary_prefix
            ),
        )
        return SearchResult(
            hits=hits,
            query_en=query_en,
            translated=translated,
            took_ms=int((time.perf_counter() - started) * 1000),
            queries=plan.queries,
            plan_source=plan.source,
            query_vector=vectors[0] if vectors else None,
        )

    def _passes_grounding_gate(self, result: SearchResult) -> bool:
        """Reject questions whose best dense match is below the relevance threshold."""
        if (
            not self.settings.absence_check_enabled
            or self.index.dense is None
            or not result.query_vector
        ):
            return True
        best = self.index.dense_search(result.query_vector, top_k=1)
        if not best:
            return False
        return best[0].score >= self.settings.absence_probe_min_dense_score

    async def _generate(self, question: str, context_hits: list[Hit], survey: bool = False):
        messages = build_answer_messages(
            question,
            build_context(context_hits, self.settings.context_max_chars),
            survey=survey,
        )
        return await self.llm.chat(
            messages,
            max_tokens=self.settings.answer_max_tokens,
            temperature=self.settings.llm_temperature,
        )

    async def _absence_probe(
        self, question: str, primary_query: str, existing_ids: set[str]
    ) -> list[Hit]:
        """Targeted search for evidence that the answer claims to be absent."""
        if not self.settings.absence_check_enabled or self.embedder is None:
            return []
        probe_query = build_probe_query(question, primary_query)
        vectors = await self._embed_queries([probe_query])
        vector = vectors[0] if vectors else None
        if vector is None or self.index.dense is None:
            return []
        dense_hits = self.index.dense_search(vector, top_k=self.settings.absence_probe_top_k)
        allowed = {
            hit.chunk_id
            for hit in dense_hits
            if hit.score >= self.settings.absence_probe_min_dense_score
        }
        if not allowed:
            return []
        candidates = self.index.search_many(
            [probe_query],
            [vector],
            top_k=self.settings.absence_probe_top_k,
            bm25_top_k=self.settings.bm25_top_k,
            dense_top_k=self.settings.dense_top_k,
            rrf_k=self.settings.rrf_k,
            max_per_doc=2,
        )
        return [
            hit
            for hit in candidates
            if hit.chunk_id in allowed and hit.chunk_id not in existing_ids
        ][:4]

    async def ask(
        self, question: str, top_k: int | None = None, user_id: int | None = None
    ) -> Answer:
        started = time.perf_counter()
        retrieve_k = min(
            max(self.settings.context_max_chunks, self.settings.retrieval_top_k),
            self.settings.max_top_k,
        )
        result = await self.search(question, top_k=top_k or retrieve_k)
        hits = result.hits
        refused = False
        answer_text = ""
        citations: list[Citation] = []
        invalid = 0
        model = ""
        tokens_in = 0
        tokens_out = 0
        absence_retried = False
        context_hits: list[Hit] = []

        if (
            not hits
            or (self.settings.min_rrf_score > 0 and hits[0].score < self.settings.min_rrf_score)
            or not self._passes_grounding_gate(result)
        ):
            refused = True
            answer_text = REFUSAL_TEXT
        else:
            context_hits = hits[: self.settings.context_max_chunks]
            survey = result.plan_source == "profile"
            response = await self._generate(question, context_hits, survey=survey)
            model = response.model
            tokens_in += response.tokens_in
            tokens_out += response.tokens_out
            raw_answer = response.content

            if claims_absence(raw_answer):
                new_hits = await self._absence_probe(
                    question, result.query_en, {hit.chunk_id for hit in context_hits}
                )
                if new_hits and self.settings.absence_retry_max > 0:
                    absence_retried = True
                    context_hits = _dedupe_hits(context_hits + new_hits)[
                        : self.settings.context_max_chunks
                    ]
                    retry = await self._generate(question, context_hits, survey=survey)
                    model = retry.model or model
                    tokens_in += retry.tokens_in
                    tokens_out += retry.tokens_out
                    raw_answer = retry.content

            answer_text = sanitize_absence(raw_answer)
            answer_text, citations, invalid_citations = validate_answer(
                answer_text, context_hits
            )
            invalid = len(invalid_citations)
            if not answer_text.strip() or (claims_absence(raw_answer) and is_pure_absence(raw_answer)):
                refused = True
                answer_text = REFUSAL_TEXT

        sources = self._sources(citations, context_hits or hits)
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
            queries=result.queries,
            plan_source=result.plan_source,
            absence_retried=absence_retried,
            context_docs=len({hit.doc_id for hit in context_hits}),
            context_hits=context_hits,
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
                n_queries=len(result.queries),
                plan_source=result.plan_source,
                absence_retried=absence_retried,
                context_docs=len({hit.doc_id for hit in context_hits}),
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
            "page": page,
            "title": title,
            "url": self.s3.url_for(doc_id, page) if self.s3 else "",
            "s3_enabled": bool(self.s3 and self.s3.enabled),
        }

    def papers(self, key_only: bool = False) -> dict:
        entries = build_paper_catalog(
            self.index.documents(),
            self.key_catalog,
            self.s3,
            key_only=key_only,
        )
        return {
            "corpus_version": self.index.stats().corpus_version,
            "total": len(entries),
            "papers": [entry.to_dict() for entry in entries],
        }

    def stats(self) -> dict:
        payload = self.index.stats().to_dict()
        payload["usage"] = self.usage.stats() if self.usage else {}
        payload["embedding_provider"] = self.settings.embedding_provider
        return payload

    def index_stats(self) -> IndexStats:
        return self.index.stats()
