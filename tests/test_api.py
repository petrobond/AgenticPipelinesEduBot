from __future__ import annotations

from fastapi.testclient import TestClient

from app.config import Settings
from app.main import app
from app.models import Citation, Hit
from app.rag.generator import Answer, SearchResult
from app.retrieval.index import IndexStats


class FakeService:
    def index_stats(self) -> IndexStats:
        return IndexStats(
            corpus_version="2026.12.01-r1",
            chunks=3,
            docs=1,
            built_at="2026-12-01T00:00:00+00:00",
            embedding_model="fake",
            dense_vectors=3,
        )

    async def search(self, query: str, top_k=None, doc_id=None, translate=True) -> SearchResult:
        hit = Hit(
            chunk_id="2401.12345#p1#c0",
            doc_id="2401.12345",
            title="Title",
            page=1,
            section="1. Introduction",
            text="text about pipelines",
            score=0.5,
        )
        return SearchResult(
            hits=[hit],
            query_en=query,
            translated=False,
            took_ms=1,
            queries=["query one", "query two"],
            plan_source="llm",
        )

    async def ask(self, question: str, top_k=None, user_id=None) -> Answer:
        citation = Citation(doc_id="2401.12345", page=1)
        return Answer(
            answer="ok [arXiv:2401.12345 p.1]",
            citations=[citation],
            sources=[
                {
                    "doc_id": "2401.12345",
                    "page": 1,
                    "label": "arXiv:2401.12345 p.1",
                    "title": "Title",
                    "url": "https://example.com/2401.12345.pdf#page=1",
                }
            ],
            hits=[],
            refused=False,
            model="fake",
            tokens_in=10,
            tokens_out=5,
            latency_ms=2,
            query_en=question,
            citation_invalid=0,
            queries=["query one", "query two"],
            plan_source="llm",
            absence_retried=True,
            context_docs=2,
        )

    def paper(self, doc_id: str, page: int = 0) -> dict:
        return {
            "doc_id": doc_id,
            "title": "Title",
            "page": page,
            "url": f"https://example.com/{doc_id}.pdf#page={page}",
            "s3_enabled": True,
        }

    def papers(self, key_only: bool = False) -> dict:
        papers = [
            {
                "doc_id": "1702.00820",
                "title": "HoloClean",
                "chunks": 62,
                "pages": 11,
                "url": "https://example.com/1702.00820.pdf",
                "key": False,
                "role": "",
                "why": "",
            },
            {
                "doc_id": "2610.02363",
                "title": "ArrivalBench",
                "chunks": 96,
                "pages": 18,
                "url": "https://example.com/2610.02363.pdf",
                "key": True,
                "role": "core",
                "why": "replay oracle",
            },
        ]
        if key_only:
            papers = [paper for paper in papers if paper["key"]]
        return {
            "corpus_version": "2026.12.01-r1",
            "total": len(papers),
            "papers": papers,
        }

    def stats(self) -> dict:
        return {"docs": 1, "chunks": 3, "usage": {"asks": 1}}


def client(service=None, token: str = "") -> TestClient:
    app.state.settings = Settings(_env_file=None, internal_api_token=token)
    app.state.service = service
    app.state.index_error = "index is not built"
    return TestClient(app)


def test_health_ok() -> None:
    response = client(FakeService()).get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["chunks"] == 3


def test_health_degraded_without_index() -> None:
    response = client(None).get("/health")
    assert response.status_code == 503
    assert response.json()["status"] == "degraded"


def test_search_and_ask() -> None:
    test_client = client(FakeService())
    search = test_client.post("/api/search", json={"query": "pipelines", "top_k": 3})
    assert search.status_code == 200
    assert search.json()["hits"][0]["doc_id"] == "2401.12345"
    assert search.json()["queries"] == ["query one", "query two"]
    assert search.json()["plan_source"] == "llm"
    ask = test_client.post("/api/ask", json={"question": "what works?"})
    assert ask.status_code == 200
    assert ask.json()["citations"][0]["label"] == "arXiv:2401.12345 p.1"
    assert ask.json()["absence_retried"] is True
    assert ask.json()["context_docs"] == 2


def test_internal_token_is_required() -> None:
    protected = client(FakeService(), token="secret")
    assert protected.post("/api/search", json={"query": "x"}).status_code == 401
    ok = protected.post(
        "/api/search", json={"query": "x"}, headers={"X-Internal-Token": "secret"}
    )
    assert ok.status_code == 200


def test_validation_error() -> None:
    assert client(FakeService()).post("/api/search", json={"query": ""}).status_code == 422


def test_paper_endpoint() -> None:
    response = client(FakeService()).get("/api/paper/2401.12345?page=4")
    assert response.status_code == 200
    assert response.json()["url"].endswith("#page=4")


def test_papers_endpoint() -> None:
    response = client(FakeService()).get("/api/papers")
    assert response.status_code == 200
    body = response.json()
    assert body["total"] == 2
    assert body["corpus_version"] == "2026.12.01-r1"
    assert [paper["doc_id"] for paper in body["papers"]] == [
        "1702.00820",
        "2610.02363",
    ]
    assert body["papers"][1]["key"] is True
    assert body["papers"][1]["role"] == "core"
    assert body["papers"][1]["url"].endswith(".pdf")


def test_papers_key_only_endpoint() -> None:
    response = client(FakeService()).get("/api/papers?key_only=true")
    assert response.status_code == 200
    body = response.json()
    assert body["total"] == 1
    assert body["papers"][0]["doc_id"] == "2610.02363"


def test_papers_requires_token() -> None:
    protected = client(FakeService(), token="secret")
    assert protected.get("/api/papers").status_code == 401
    ok = protected.get("/api/papers", headers={"X-Internal-Token": "secret"})
    assert ok.status_code == 200


def test_papers_without_index_returns_503() -> None:
    assert client(None).get("/api/papers").status_code == 503
