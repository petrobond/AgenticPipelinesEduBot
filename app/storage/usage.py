from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any


class UsageLog:
    """Append-only JSONL usage log (replaces the Postgres store from gostrag)."""

    def __init__(self, path: Path) -> None:
        self.path = path

    def log(self, **event: Any) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = {"ts": datetime.now(UTC).isoformat(timespec="seconds"), **event}
        with self.path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(payload, ensure_ascii=False) + "\n")

    def _events(self, days: int) -> list[dict]:
        if not self.path.exists():
            return []
        cutoff = datetime.now(UTC) - timedelta(days=days)
        events: list[dict] = []
        for line in self.path.read_text(encoding="utf-8").splitlines():
            try:
                event = json.loads(line)
                stamp = datetime.fromisoformat(str(event.get("ts", "")))
            except (ValueError, json.JSONDecodeError):
                continue
            if stamp >= cutoff:
                events.append(event)
        return events

    def stats(self, days: int = 7) -> dict:
        events = self._events(days)
        asks = [event for event in events if event.get("kind") == "ask"]
        latencies = sorted(float(event.get("latency_ms", 0)) for event in asks)

        def percentile(value: float) -> float:
            if not latencies:
                return 0.0
            index = min(len(latencies) - 1, int(round((len(latencies) - 1) * value)))
            return latencies[index]

        return {
            "days": days,
            "events": len(events),
            "asks": len(asks),
            "refusals": sum(1 for event in asks if event.get("refused")),
            "citation_invalid": sum(int(event.get("citation_invalid", 0)) for event in asks),
            "tokens_in": sum(int(event.get("tokens_in", 0)) for event in asks),
            "tokens_out": sum(int(event.get("tokens_out", 0)) for event in asks),
            "users": len({event.get("user_id") for event in asks if event.get("user_id")}),
            "latency_p50_ms": round(percentile(0.5), 1),
            "latency_p95_ms": round(percentile(0.95), 1),
        }
