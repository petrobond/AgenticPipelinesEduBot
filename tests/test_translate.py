from __future__ import annotations

from pathlib import Path

from app.rag.translate import TranslationCache, looks_english


def test_looks_english() -> None:
    assert looks_english("self-healing data pipelines")
    assert not looks_english("диагностика и восстановление пайплайнов")


def test_translation_cache_roundtrip(tmp_path: Path) -> None:
    path = tmp_path / "cache.json"
    cache = TranslationCache(path)
    cache.put("Как проверить ремонт?", "how to verify the repair?")
    assert cache.get("как проверить ремонт?") == "how to verify the repair?"
    reloaded = TranslationCache(path)
    assert reloaded.get("Как проверить ремонт?") == "how to verify the repair?"
