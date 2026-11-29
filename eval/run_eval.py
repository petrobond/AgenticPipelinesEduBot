from __future__ import annotations

import json
import re
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path

import yaml

from app.config import Settings
from app.logging import get_logger
from app.rag.bootstrap import build_service

log = get_logger(__name__)
SOURCE_RE = re.compile(r"^(?:arXiv:)?(?P<doc>\d{4}\.\d{4,5})(?:\s+p\.(?P<page>\d+))?$")


def parse_source(value: str) -> tuple[str, int | None]:
    match = SOURCE_RE.match(value.strip())
    if not match:
        raise ValueError(f"bad expected source: {value!r}")
    page = match.group("page")
    return match.group("doc"), int(page) if page else None


def hit_matches(hit, sources: list[tuple[str, int | None]], tolerance: int = 3) -> bool:
    return any(
        hit.doc_id == doc_id and (page is None or abs(hit.page - page) <= tolerance)
        for doc_id, page in sources
    )


def _mean(values: list[float]) -> float:
    return round(sum(values) / len(values), 4) if values else 0.0


def _aggregate(rows: list[dict]) -> dict:
    return {
        "n": len(rows),
        "recall@5": _mean([row["recall@5"] for row in rows]),
        "recall@10": _mean([row["recall@10"] for row in rows]),
        "mrr": _mean([row["mrr"] for row in rows]),
    }


async def run_eval(
    settings: Settings,
    gold_path: Path = Path("eval/gold_set.yaml"),
    ask: bool = False,
    translate: bool = False,
    limit: int | None = None,
    report_path: Path | None = None,
) -> dict:
    gold = yaml.safe_load(gold_path.read_text(encoding="utf-8"))
    service = build_service(settings)
    rows: list[dict] = []
    by_category: dict[str, list[dict]] = defaultdict(list)

    for item in gold.get("questions", [])[:limit]:
        sources = [parse_source(value) for value in item.get("expected_sources", [])]
        if translate:
            query, _ = await service.translator.to_english(item["question"])
        else:
            query = item.get("query") or item["question"]
        result = await service.search(query, top_k=10, translate=False)
        ranks = [
            rank
            for rank, hit in enumerate(result.hits, start=1)
            if hit_matches(hit, sources)
        ]
        row: dict = {
            "id": item["id"],
            "category": item["category"],
            "expect_refusal": bool(item.get("expect_refusal")),
            "query": query,
            "recall@5": 1.0 if ranks and ranks[0] <= 5 else 0.0,
            "recall@10": 1.0 if ranks else 0.0,
            "mrr": round(1.0 / ranks[0], 4) if ranks else 0.0,
            "first_rank": ranks[0] if ranks else None,
            "top_doc": result.hits[0].doc_id if result.hits else "",
        }
        if ask:
            answer = await service.ask(item["question"], top_k=5)
            row.update(
                refused=answer.refused,
                citation_validity=answer.citation_validity,
                citations=[citation.label for citation in answer.citations],
                answer=answer.answer[:400],
            )
        rows.append(row)
        if not row["expect_refusal"]:
            by_category[item["category"]].append(row)

    retrieval_rows = [row for row in rows if not row["expect_refusal"]]
    summary = _aggregate(retrieval_rows)
    if ask:
        answered = [
            row for row in retrieval_rows if not row.get("refused") and "citation_validity" in row
        ]
        out_of_corpus = [row for row in rows if row["expect_refusal"]]
        summary["citation_validity"] = _mean(
            [float(row["citation_validity"]) for row in answered]
        )
        summary["refusal_accuracy"] = _mean(
            [1.0 if row.get("refused") else 0.0 for row in out_of_corpus]
        )
        summary["answered"] = len(answered)
        summary["out_of_corpus"] = len(out_of_corpus)

    stats = service.index_stats()
    report = {
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "corpus_version": stats.corpus_version,
        "chunks": stats.chunks,
        "docs": stats.docs,
        "ask_mode": ask,
        "summary": summary,
        "by_category": {name: _aggregate(items) for name, items in sorted(by_category.items())},
        "questions": rows,
    }
    if report_path is not None:
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report
