from __future__ import annotations

from pathlib import Path

from app.storage.usage import UsageLog


def test_usage_stats(tmp_path: Path) -> None:
    log = UsageLog(tmp_path / "usage.jsonl")
    log.log(kind="ask", user_id=1, refused=False, latency_ms=100, tokens_in=10, tokens_out=5)
    log.log(kind="ask", user_id=1, refused=True, latency_ms=300, tokens_in=1, tokens_out=0)
    log.log(kind="search", user_id=2)
    stats = log.stats(days=1)
    assert stats["asks"] == 2
    assert stats["refusals"] == 1
    assert stats["tokens_in"] == 11
    assert stats["users"] == 1
    assert stats["latency_p95_ms"] >= stats["latency_p50_ms"]
