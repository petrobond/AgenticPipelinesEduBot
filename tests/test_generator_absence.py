from __future__ import annotations

from types import SimpleNamespace

from app.config import Settings
from app.models import Hit
from app.rag.generator import RAGService
from app.rag.prompts import REFUSAL_TEXT
from app.retrieval.index import IndexStats


class FakeEmbedder:
    dim = 2

    async def aembed_documents(self, texts):
        return [[0.1, 0.2] for _ in texts]

    async def aembed_query(self, text):
        return [0.1, 0.2]


class FakeLLM:
    def __init__(self, contents: list[str]) -> None:
        self.contents = list(contents)
        self.calls = 0

    async def chat(self, messages, max_tokens=1600, temperature=0.2):
        self.calls += 1
        content = self.contents.pop(0) if self.contents else ""
        return SimpleNamespace(content=content, model="fake", tokens_in=1, tokens_out=1)


class FakeIndex:
    dense = object()

    def __init__(self, context_hit: Hit, probe_hits: list[Hit], gate_score: float = 0.9) -> None:
        self.context_hit = context_hit
        self.probe_hits = probe_hits
        self.gate_score = gate_score
        self.search_calls = 0

    def search_many(self, queries, vectors=None, **kwargs):
        self.search_calls += 1
        if self.search_calls == 1:
            return [self.context_hit]
        return list(self.probe_hits)

    def dense_search(self, vector, top_k=24):
        if top_k == 1:
            return [make_hit(self.context_hit.doc_id, self.context_hit.page, score=self.gate_score)]
        return list(self.probe_hits)

    def chunk_titles(self):
        return {}

    def stats(self):
        return IndexStats("test", 1, 1, "", "", 0)


def make_hit(doc_id: str, page: int, score: float = 0.03) -> Hit:
    return Hit(
        chunk_id=f"{doc_id}#p{page}#c0",
        doc_id=doc_id,
        title="Title",
        page=page,
        section="",
        text=f"text {doc_id} {page}",
        score=score,
    )


def make_settings(**overrides) -> Settings:
    values = {
        "multi_query_enabled": False,
        "absence_check_enabled": True,
        "absence_probe_min_dense_score": 0.0,
        "absence_probe_top_k": 5,
        "absence_retry_max": 1,
        "context_max_chunks": 3,
        "retrieval_top_k": 3,
        "max_top_k": 10,
    }
    values.update(overrides)
    return Settings(_env_file=None, **values)


def make_service(
    context_hit: Hit,
    probe_hits: list[Hit],
    contents: list[str],
    gate_score: float = 0.9,
):
    return RAGService(
        settings=make_settings(),
        index=FakeIndex(context_hit, probe_hits, gate_score=gate_score),
        llm=FakeLLM(contents),
        embedder=FakeEmbedder(),
        s3=None,
        usage=None,
    )


async def test_absence_triggers_probe_and_retry() -> None:
    service = make_service(
        make_hit("2608.01955", 9),
        [make_hit("2610.02363", 1, score=0.9)],
        [
            "В литературе это не обсуждается.",
            "Есть проверка через оракул [arXiv:2610.02363 p.1].",
        ],
    )
    answer = await service.ask("verification of pipeline repair")
    assert answer.absence_retried is True
    assert answer.refused is False
    assert [citation.label for citation in answer.citations] == ["arXiv:2610.02363 p.1"]


async def test_absence_without_evidence_becomes_scoped_refusal() -> None:
    service = make_service(
        make_hit("2608.01955", 9),
        [],
        ["В литературе это не обсуждается."],
    )
    answer = await service.ask("verification of pipeline repair")
    assert answer.absence_retried is False
    assert answer.refused is True
    assert answer.answer == REFUSAL_TEXT


async def test_partial_answer_keeps_citations_and_softens_claim() -> None:
    service = make_service(
        make_hit("2608.01955", 9),
        [],
        ["Blast radius описан [arXiv:2608.01955 p.9]. False repair не обсуждается."],
    )
    answer = await service.ask("verification of pipeline repair")
    assert answer.refused is False
    assert len(answer.citations) == 1
    assert "в найденных фрагментах не обсуждается" in answer.answer



async def test_absence_with_spurious_citation_is_still_refused() -> None:
    service = make_service(
        make_hit("2608.01955", 9),
        [],
        ["В предоставленных фрагментах нет информации о цене [arXiv:2608.01955 p.9]."],
    )
    answer = await service.ask("verification of pipeline repair")
    assert answer.refused is True
    assert answer.answer == REFUSAL_TEXT



async def test_no_answer_marker_is_refused() -> None:
    service = make_service(make_hit("2608.01955", 9), [], ["НЕТ_ОТВЕТА"])
    answer = await service.ask("verification of pipeline repair")
    assert answer.refused is True
    assert answer.answer == REFUSAL_TEXT


async def test_low_dense_score_is_refused_before_generation() -> None:
    service = RAGService(
        settings=make_settings(absence_probe_min_dense_score=0.52),
        index=FakeIndex(make_hit("2608.01955", 9), [], gate_score=0.1),
        llm=FakeLLM(["should not be called"]),
        embedder=FakeEmbedder(),
        s3=None,
        usage=None,
    )
    answer = await service.ask("verification of pipeline repair")
    assert answer.refused is True
    assert answer.answer == REFUSAL_TEXT
