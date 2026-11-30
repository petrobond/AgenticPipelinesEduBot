from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from app.config import Settings
from app.rag.planner import QueryPlanner, is_broad_question
from app.rag.terms import TermCatalog

ROOT = Path(__file__).resolve().parents[1]
CATALOG_PATH = ROOT / "corpus" / "terms.yaml"


class FakeLLM:
    def __init__(self, content: str = '["oracle method query"]') -> None:
        self.content = content
        self.calls = 0

    async def chat(self, messages, max_tokens=250, temperature=0.0):
        self.calls += 1
        return SimpleNamespace(content=self.content, model="fake", tokens_in=1, tokens_out=1)


def make_settings(tmp_path: Path, **overrides) -> Settings:
    values = {
        "multi_query_enabled": True,
        "multi_query_max": 3,
        "multi_query_min_chars": 120,
        "multi_query_cache_path": str(tmp_path / "plan.json"),
        "term_catalog_enabled": True,
        "term_catalog_path": str(CATALOG_PATH),
    }
    values.update(overrides)
    return Settings(_env_file=None, **values)


def catalog() -> TermCatalog:
    return TermCatalog.load(CATALOG_PATH)


def test_oracle_questions_are_broad() -> None:
    terms = catalog()
    assert is_broad_question("что за метод оракула?", 120, terms)
    assert is_broad_question("в каком смысле в корпусе используется термин оракул", 120, terms)
    assert not is_broad_question("Что такое Oracle Database?", 120, terms)
    assert not is_broad_question("Кто автор OpenRCA?", 120, terms)


@pytest.mark.asyncio
async def test_oracle_profile_queries(tmp_path: Path) -> None:
    llm = FakeLLM()
    planner = QueryPlanner(llm, make_settings(tmp_path))
    plan = await planner.plan("что за метод оракула?", "oracle method")
    assert plan.source == "profile"
    assert plan.broad is True
    assert len(plan.queries) == 3
    assert plan.queries[0].startswith("oracle expected solution")
    assert "test oracle" in plan.queries[1]
    assert "diagnosis mitigation" in plan.queries[2]
    assert plan.weights == [1.0, 0.7, 0.7]
    assert plan.max_per_doc == 2
    assert llm.calls == 0


@pytest.mark.asyncio
async def test_oracle_profile_respects_max(tmp_path: Path) -> None:
    planner = QueryPlanner(
        FakeLLM(), make_settings(tmp_path, multi_query_max=2)
    )
    plan = await planner.plan("что за метод оракула?", "oracle method")
    assert len(plan.queries) == 2
    assert "test oracle" in plan.queries[1]


@pytest.mark.asyncio
async def test_oracle_profile_bypassed_when_disabled(tmp_path: Path) -> None:
    planner = QueryPlanner(
        FakeLLM(), make_settings(tmp_path, multi_query_enabled=False)
    )
    plan = await planner.plan("что за метод оракула?", "oracle method")
    assert plan.queries == ["oracle method"]
    assert plan.source == "single"
    assert plan.broad is True


@pytest.mark.asyncio
async def test_profile_ignores_cache(tmp_path: Path) -> None:
    planner = QueryPlanner(FakeLLM(), make_settings(tmp_path))
    planner.cache.put("что за метод оракула?", ["bad cached query"])
    plan = await planner.plan("что за метод оракула?", "oracle method")
    assert plan.source == "profile"
    assert "bad cached query" not in plan.queries


@pytest.mark.asyncio
async def test_term_catalog_disabled(tmp_path: Path) -> None:
    llm = FakeLLM()
    planner = QueryPlanner(
        llm, make_settings(tmp_path, term_catalog_enabled=False)
    )
    plan = await planner.plan("что за метод оракула?", "oracle method")
    assert plan.source != "profile"
    assert llm.calls == 1
