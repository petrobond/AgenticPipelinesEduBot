from __future__ import annotations

from app.config import Settings
from app.embeddings.factory import get_embedder
from app.llm.chain import LLMChain
from app.logging import get_logger
from app.rag.generator import RAGService
from app.rag.translate import QueryTranslator
from app.retrieval.index import SearchIndex
from app.storage.s3 import S3Store
from app.storage.usage import UsageLog

log = get_logger(__name__)


def build_service(settings: Settings, load_index: bool = True) -> RAGService:
    index = SearchIndex.load(settings.index_path) if load_index else None
    if index is None:
        raise RuntimeError("index is required")
    llm = LLMChain(settings)
    embedder = None
    try:
        embedder = get_embedder(settings)
    except (RuntimeError, ValueError) as exc:
        log.warning("embedder_disabled", error=str(exc)[:200])
    return RAGService(
        settings=settings,
        index=index,
        llm=llm,
        embedder=embedder,
        s3=S3Store(settings),
        usage=UsageLog(settings.index_path / "usage.jsonl"),
        translator=QueryTranslator(llm, settings.translation_cache_file),
    )
