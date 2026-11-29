from __future__ import annotations

import time
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

import structlog
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from app.api.routes import api, router
from app.config import get_settings
from app.embeddings.factory import get_embedder
from app.llm.chain import LLMChain, LLMUnavailable
from app.logging import configure_logging, get_logger
from app.rag.generator import RAGService
from app.rag.translate import QueryTranslator
from app.retrieval.index import IndexNotBuiltError, SearchIndex
from app.storage.s3 import S3Store
from app.storage.usage import UsageLog

settings = get_settings()
log = get_logger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    configure_logging(settings.log_level, settings.log_file or None)
    app.state.settings = settings
    app.state.service = None
    app.state.index_error = ""
    try:
        index = SearchIndex.load(settings.index_path)
    except IndexNotBuiltError as exc:
        app.state.index_error = str(exc)
        log.error("index_not_built", error=str(exc))
        yield
        return

    llm = LLMChain(settings)
    embedder = None
    try:
        embedder = get_embedder(settings)
    except (RuntimeError, ValueError) as exc:
        log.warning("embedder_disabled", error=str(exc)[:200])
    service = RAGService(
        settings=settings,
        index=index,
        llm=llm,
        embedder=embedder,
        s3=S3Store(settings),
        usage=UsageLog(settings.index_path / "usage.jsonl"),
        translator=QueryTranslator(llm, settings.translation_cache_file),
    )
    app.state.service = service
    stats = index.stats()
    log.info(
        "service_ready",
        version=settings.app_version,
        corpus_version=stats.corpus_version,
        chunks=stats.chunks,
        docs=stats.docs,
        dense=stats.dense_vectors,
        llm_configured=llm.configured,
        embedding_provider=settings.embedding_provider,
    )
    yield


app = FastAPI(
    title="litrag",
    version=settings.app_version,
    description="RAG over arXiv papers on LLM agents for data pipelines",
    lifespan=lifespan,
)
app.include_router(router)
app.include_router(api)


@app.middleware("http")
async def request_context(request: Request, call_next):
    request_id = request.headers.get("X-Request-ID") or uuid.uuid4().hex[:12]
    structlog.contextvars.bind_contextvars(request_id=request_id, route=request.url.path)
    started = time.perf_counter()
    response = await call_next(request)
    response.headers["X-Request-ID"] = request_id
    log.info(
        "http_request",
        method=request.method,
        status=response.status_code,
        latency_ms=int((time.perf_counter() - started) * 1000),
    )
    structlog.contextvars.clear_contextvars()
    return response


@app.exception_handler(LLMUnavailable)
async def llm_unavailable_handler(request: Request, exc: LLMUnavailable) -> JSONResponse:
    log.error("llm_unavailable", error=str(exc)[:300])
    return JSONResponse(status_code=502, content={"detail": "LLM is unavailable", "error": str(exc)[:300]})


@app.exception_handler(ValueError)
async def value_error_handler(request: Request, exc: ValueError) -> JSONResponse:
    return JSONResponse(status_code=400, content={"detail": str(exc)})


@app.get("/")
def root() -> dict:
    return {
        "name": "litrag",
        "version": settings.app_version,
        "docs": "/docs",
        "health": "/health",
    }
