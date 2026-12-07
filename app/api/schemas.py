from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field


class SearchRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    query: str = Field(min_length=1, max_length=2000)
    top_k: int | None = Field(default=None, ge=1, le=50)
    doc_id: str | None = Field(default=None, pattern=r"^\d{4}\.\d{4,5}$")


class HitModel(BaseModel):
    chunk_id: str
    doc_id: str
    title: str
    page: int
    section: str
    snippet: str
    score: float
    source: str


class SearchResponse(BaseModel):
    query_en: str
    translated: bool
    took_ms: int
    hits: list[HitModel]
    queries: list[str] = []
    plan_source: str = "single"


class AskRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    question: str = Field(min_length=3, max_length=2000)
    top_k: int | None = Field(default=None, ge=1, le=50)


class CitationModel(BaseModel):
    doc_id: str
    page: int
    label: str


class SourceModel(BaseModel):
    doc_id: str
    title: str
    page: int
    label: str
    url: str


class PaperModel(BaseModel):
    doc_id: str
    title: str
    chunks: int
    pages: int
    url: str
    key: bool = False
    role: str = ""
    why: str = ""


class PapersResponse(BaseModel):
    corpus_version: str
    total: int
    papers: list[PaperModel]


class UsageModel(BaseModel):
    model: str
    tokens_in: int
    tokens_out: int


class AskResponse(BaseModel):
    answer: str
    citations: list[CitationModel]
    sources: list[SourceModel]
    usage: UsageModel
    refused: bool
    citation_validity: float
    citation_invalid: int
    latency_ms: int
    query_en: str
    api_version: str
    queries: list[str] = []
    plan_source: str = "single"
    absence_retried: bool = False
    context_docs: int = 0


class PaperResponse(BaseModel):
    doc_id: str
    title: str
    page: int
    url: str
    s3_enabled: bool
