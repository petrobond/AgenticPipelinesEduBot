from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path

from app.config import Settings
from app.llm.chain import LLMChain
from app.logging import get_logger
from app.rag.prompts import build_plan_messages
from app.rag.translate import looks_english

log = get_logger(__name__)
CACHE_VERSION = "v1"
BROAD_MARKERS = (
    "какие",
    "что известно",
    "подходы",
    "сравни",
    "обзор",
    "как измеряют",
    "где обсуждают",
    "какие работы",
    "what approaches",
    "what is known",
    "survey",
    "compare",
    "landscape",
    "how do",
    "how is",
    "which approaches",
    "как в литературе",
    "lineage",
    "провенанс",
)
QUERY_TOKEN_RE = re.compile(r"[A-Za-z][A-Za-z0-9\-]{3,}")


@dataclass(slots=True)
class QueryPlan:
    queries: list[str]
    source: str
    broad: bool


def _cache_key(question: str) -> str:
    normalized = " ".join(question.lower().split())
    return hashlib.sha256(f"{CACHE_VERSION}|{normalized}".encode()).hexdigest()


def is_broad_question(question: str, min_chars: int) -> bool:
    value = question.strip()
    if not value:
        return False
    if len(value) >= min_chars:
        return True
    lowered = value.lower()
    return any(marker in lowered for marker in BROAD_MARKERS)


def parse_queries(text: str, max_queries: int) -> list[str]:
    """Parse an LLM answer as JSON array or newline list; keep English queries only."""
    cleaned = text.strip().removeprefix("```json").removeprefix("```").removesuffix("```")
    candidates: list[str] = []
    try:
        data = json.loads(cleaned)
        if isinstance(data, list):
            candidates = [str(item) for item in data]
    except json.JSONDecodeError:
        candidates = []
    if not candidates:
        for line in cleaned.splitlines():
            value = line.strip().strip("-*•").strip().strip('"\'`[]')
            if value:
                candidates.append(value)
    queries: list[str] = []
    seen: set[str] = set()
    for candidate in candidates:
        value = " ".join(candidate.split())
        if len(value) < 4 or not looks_english(value):
            continue
        if len(QUERY_TOKEN_RE.findall(value)) < 2:
            continue
        key = value.lower()
        if key in seen:
            continue
        seen.add(key)
        queries.append(value)
        if len(queries) >= max_queries:
            break
    return queries


class PlanCache:
    def __init__(self, path: Path) -> None:
        self.path = path
        self._data: dict[str, list[str]] = {}
        if path.exists():
            try:
                payload = json.loads(path.read_text(encoding="utf-8"))
                if isinstance(payload, dict):
                    self._data = {
                        str(key): [str(item) for item in value]
                        for key, value in payload.items()
                        if isinstance(value, list)
                    }
            except json.JSONDecodeError:
                self._data = {}

    def get(self, question: str) -> list[str] | None:
        return self._data.get(_cache_key(question))

    def put(self, question: str, queries: list[str]) -> None:
        self._data[_cache_key(question)] = queries
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(self._data, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(self.path)


class QueryPlanner:
    """Split broad questions into 2-3 English search queries with cache and fallback."""

    def __init__(self, llm: LLMChain, settings: Settings) -> None:
        self.llm = llm
        self.settings = settings
        self.enabled = settings.multi_query_enabled
        self.cache = PlanCache(settings.multi_query_cache_file)

    def _merge(self, primary: str, extras: list[str]) -> list[str]:
        merged = [primary]
        for query in extras:
            value = query.strip()
            if not value or value.lower() == primary.lower():
                continue
            if value.lower() not in {item.lower() for item in merged}:
                merged.append(value)
        return merged[: self.settings.multi_query_max]

    async def plan(self, question: str, primary_query: str) -> QueryPlan:
        primary = primary_query.strip()
        broad = is_broad_question(question, self.settings.multi_query_min_chars)
        if not self.enabled or not broad:
            return QueryPlan([primary], "single", broad)

        cached = self.cache.get(question)
        if cached:
            merged = self._merge(primary, cached)
            if len(merged) > 1:
                return QueryPlan(merged, "cache", True)

        try:
            response = await self.llm.chat(
                build_plan_messages(question, self.settings.multi_query_max),
                max_tokens=250,
                temperature=0.0,
            )
        except Exception as exc:  # noqa: BLE001 - planner must never break search
            log.warning("query_plan_failed", error=str(exc)[:200])
            return QueryPlan([primary], "fallback", True)

        subqueries = parse_queries(response.content, self.settings.multi_query_max)
        merged = self._merge(primary, subqueries)
        if len(merged) < 2:
            return QueryPlan([primary], "fallback", True)
        self.cache.put(question, merged[1:])
        return QueryPlan(merged, "llm", True)
