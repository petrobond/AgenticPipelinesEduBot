from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

from app.llm.chain import LLMChain, LLMUnavailable
from app.logging import get_logger
from app.rag.prompts import build_translate_messages

log = get_logger(__name__)
CACHE_VERSION = "v2"


def _cache_key(text: str) -> str:
    normalized = " ".join(text.lower().split())
    return hashlib.sha256(f"{CACHE_VERSION}|{normalized}".encode()).hexdigest()


def looks_english(text: str) -> bool:
    return bool(text) and all(ord(char) < 128 for char in text)


class TranslationCache:
    def __init__(self, path: Path) -> None:
        self.path = path
        self._data: dict[str, str] = {}
        if path.exists():
            try:
                self._data = json.loads(path.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                self._data = {}

    def get(self, text: str) -> str | None:
        return self._data.get(_cache_key(text))

    def put(self, text: str, translation: str) -> None:
        self._data[_cache_key(text)] = translation
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(self._data, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(self.path)


class QueryTranslator:
    def __init__(self, llm: LLMChain, cache_path: Path) -> None:
        self.llm = llm
        self.cache = TranslationCache(cache_path)

    async def _attempt(self, question: str, strict: bool) -> str:
        try:
            result = await self.llm.chat(
                build_translate_messages(question, strict=strict),
                max_tokens=200,
                temperature=0.0,
            )
        except LLMUnavailable as exc:
            log.warning("translation_failed", error=str(exc)[:200])
            return ""
        query = re.sub(r"^[\"'`]+|[\"'`]+$", "", result.content.strip())
        return " ".join(query.split())[:400]

    async def to_english(self, question: str) -> tuple[str, bool]:
        """Return (query, translated). Falls back to the original text."""
        question = question.strip()
        if not question or looks_english(question):
            return question, False
        cached = self.cache.get(question)
        if cached:
            return cached, True

        query = await self._attempt(question, strict=False)
        if query and not looks_english(query):
            log.info("translation_retry_strict")
            query = await self._attempt(question, strict=True)
        if not query or not looks_english(query):
            log.warning("translation_not_english", query=query[:120])
            return question, False
        self.cache.put(question, query)
        return query, True
