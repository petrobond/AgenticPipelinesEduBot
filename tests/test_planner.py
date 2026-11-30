from __future__ import annotations

from types import SimpleNamespace

import pytest

from app.config import Settings
from app.rag.planner import QueryPlanner, is_broad_question, parse_queries


class FakeLLM:
    def __init__(self, content: str = "", error: Exception | None = None) -> None:
        self.content = content
        self.error = error
        self.calls = 0

    async def chat(self, messages, max_tokens=250, temperature=0.0):
        self.calls += 1
        if self.error is not None:
            raise self.error
        return SimpleNamespace(content=self.content, model="fake", tokens_in=1, tokens_out=1)


def make_settings(tmp_path, **overrides) -> Settings:
    values = {
        "multi_query_enabled": True,
        "multi_query_max": 3,
        "multi_query_min_chars": 120,
        "multi_query_cache_path": str(tmp_path / "plan.json"),
    }
    values.update(overrides)
    return Settings(_env_file=None, **values)


def test_is_broad_question() -> None:
    assert is_broad_question("x" * 130, 120)
    assert is_broad_question("Какие подходы к верификации описаны?", 120)
    assert not is_broad_question("Кто автор OpenRCA?", 120)


def test_parse_queries_variants() -> None:
    assert parse_queries('["pipeline repair", "repair metrics"]', 3) == [
        "pipeline repair",
        "repair metrics",
    ]
    assert parse_queries('```json\n["a query here", "b query here"]\n```', 3) == [
        "a query here",
        "b query here",
    ]
    parsed = parse_queries("- pipeline repair\n- repair metrics\n- pipeline repair", 3)
    assert parsed == ["pipeline repair", "repair metrics"]
    assert parse_queries("стоимость токенов 2026\nещё запрос", 3) == []


@pytest.mark.asyncio
async def test_plan_uses_llm_and_cache(tmp_path) -> None:
    llm = FakeLLM('["pipeline repair verification", "repair regression metrics"]')
    planner = QueryPlanner(llm, make_settings(tmp_path, multi_query_min_chars=0))
    first = await planner.plan("broad question about repair", "primary query")
    assert first.source == "llm"
    assert first.queries[0] == "primary query"
    assert len(first.queries) == 3
    second = await planner.plan("broad question about repair", "primary query")
    assert second.source == "cache"
    assert llm.calls == 1


@pytest.mark.asyncio
async def test_plan_falls_back_on_error(tmp_path) -> None:
    llm = FakeLLM(error=RuntimeError("boom"))
    planner = QueryPlanner(llm, make_settings(tmp_path, multi_query_min_chars=0))
    plan = await planner.plan("broad question about repair", "primary query")
    assert plan.queries == ["primary query"]
    assert plan.source == "fallback"


@pytest.mark.asyncio
async def test_plan_disabled_or_narrow(tmp_path) -> None:
    llm = FakeLLM('["pipeline repair verification"]')
    planner = QueryPlanner(llm, make_settings(tmp_path, multi_query_enabled=False))
    plan = await planner.plan("broad question about repair", "primary query")
    assert plan.queries == ["primary query"]
    assert plan.source == "single"
    assert llm.calls == 0

    planner = QueryPlanner(llm, make_settings(tmp_path))
    plan = await planner.plan("short question", "primary query")
    assert plan.queries == ["primary query"]
    assert llm.calls == 0


def test_broad_markers_cover_meetings_and_lineage() -> None:
    assert is_broad_question("Как в литературе проверяют, что ремонт сработал?", 120)
    assert is_broad_question("Как lineage и провенанс используются для диагностики?", 120)
