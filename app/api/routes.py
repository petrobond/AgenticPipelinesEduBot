from __future__ import annotations

import re
from typing import Annotated

from fastapi import APIRouter, Depends, Header, HTTPException, Request
from fastapi.responses import JSONResponse

from app.api.schemas import (
    AskRequest,
    AskResponse,
    CitationModel,
    HitModel,
    PaperResponse,
    PapersResponse,
    SearchRequest,
    SearchResponse,
    SourceModel,
    UsageModel,
)
from app.rag.generator import RAGService

router = APIRouter()


def require_token(
    request: Request, x_internal_token: str | None = Header(default=None, alias="X-Internal-Token")
) -> None:
    expected = request.app.state.settings.internal_api_token
    if expected and x_internal_token != expected:
        raise HTTPException(status_code=401, detail="invalid internal token")


def get_service(request: Request) -> RAGService:
    service = getattr(request.app.state, "service", None)
    if service is None:
        raise HTTPException(status_code=503, detail="index is not built")
    return service


@router.get("/health")
def health(request: Request) -> JSONResponse:
    settings = request.app.state.settings
    service: RAGService | None = getattr(request.app.state, "service", None)
    payload: dict = {
        "status": "ok" if service else "degraded",
        "version": settings.app_version,
        "api_version": settings.api_version,
    }
    if service is None:
        payload["error"] = getattr(request.app.state, "index_error", "index is not built")
        return JSONResponse(status_code=503, content=payload)
    stats = service.index_stats()
    payload.update(
        corpus_version=stats.corpus_version,
        chunks=stats.chunks,
        docs=stats.docs,
        dense=stats.dense_vectors,
        embedding_model=stats.embedding_model,
    )
    return JSONResponse(status_code=200, content=payload)


api = APIRouter(prefix="/api", dependencies=[Depends(require_token)])
ServiceDep = Annotated[RAGService, Depends(get_service)]


@api.post("/search", response_model=SearchResponse)
async def search(payload: SearchRequest, service: ServiceDep) -> SearchResponse:
    result = await service.search(payload.query, top_k=payload.top_k, doc_id=payload.doc_id)
    return SearchResponse(
        query_en=result.query_en,
        translated=result.translated,
        took_ms=result.took_ms,
        hits=[HitModel(**hit.to_dict()) for hit in result.hits],
        queries=result.queries,
        plan_source=result.plan_source,
    )


@api.post("/ask", response_model=AskResponse)
async def ask(
    payload: AskRequest,
    request: Request,
    service: ServiceDep,
) -> AskResponse:
    user_id_header = request.headers.get("X-User-Id", "")
    user_id = int(user_id_header) if user_id_header.isdigit() else None
    answer = await service.ask(payload.question, top_k=payload.top_k, user_id=user_id)
    return AskResponse(
        answer=answer.answer,
        citations=[CitationModel(**citation.to_dict()) for citation in answer.citations],
        sources=[SourceModel(**source) for source in answer.sources],
        usage=UsageModel(
            model=answer.model, tokens_in=answer.tokens_in, tokens_out=answer.tokens_out
        ),
        refused=answer.refused,
        citation_validity=answer.citation_validity,
        citation_invalid=answer.citation_invalid,
        latency_ms=answer.latency_ms,
        query_en=answer.query_en,
        api_version=request.app.state.settings.api_version,
        queries=answer.queries,
        plan_source=answer.plan_source,
        absence_retried=answer.absence_retried,
        context_docs=answer.context_docs,
    )


@api.get("/paper/{doc_id}", response_model=PaperResponse)
def paper(doc_id: str, service: ServiceDep, page: int = 0) -> PaperResponse:
    if not re.fullmatch(r"\d{4}\.\d{4,5}", doc_id):
        raise HTTPException(status_code=400, detail="doc_id must look like 2401.12345")
    if not 0 <= page <= 9999:
        raise HTTPException(status_code=400, detail="page out of range")
    return PaperResponse(**service.paper(doc_id, page))


@api.get("/papers", response_model=PapersResponse)
def papers(service: ServiceDep, key_only: bool = False) -> PapersResponse:
    return PapersResponse(**service.papers(key_only=key_only))


@api.get("/stats")
def stats(service: ServiceDep) -> dict:
    return service.stats()
