from __future__ import annotations

from app.config import Settings
from app.rag.generator import RAGService
from app.rag.planner import QueryPlan


class FakePlanner:
    def __init__(self) -> None:
        self.question: str | None = None

    async def plan(self, question: str, primary_query: str) -> QueryPlan:
        self.question = question
        return QueryPlan([primary_query], "single", False)


class FakeIndex:
    def search_many(self, *args, **kwargs):
        return []


async def test_search_uses_original_question_for_planning() -> None:
    planner = FakePlanner()
    service = RAGService(
        settings=Settings(_env_file=None),
        index=FakeIndex(),
        llm=object(),
        embedder=None,
        planner=planner,
    )
    result = await service.search(
        "english gold query", plan_question="исходный русский вопрос"
    )
    assert planner.question == "исходный русский вопрос"
    assert result.queries == ["english gold query"]
