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
from app.rag.prompts import NO_ANSWER_MARKER

log = get_logger(__name__)
SOURCE_RE = re.compile(r"^(?:arXiv:)?(?P<doc>\d{4}\.\d{4,5})(?:\s+p\.(?P<page>\d+))?$")
ABSENCE_MARKERS = (
    "не обсуждается",
    "не рассматривается",
    "не описано",
    "не описан",
    "отсутствует информация",
    "нет информации",
    "нет ответа",
    "not discussed",
    "not covered",
    "no information",
)
CONTRAST_MARKERS = ("однако", "но ", "при этом", "тем не менее", "с другой стороны")
COVERAGE_KEYS = (
    "cluster_coverage@5",
    "cluster_coverage@10",
    "diversity@10",
    "answer_cluster_coverage",
    "absence_false_positive",
)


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


def serialize_context(
    hits: list, limit: int = 14, max_chars: int = 700
) -> list[dict]:
    """Serialize retrieved context for the DeepSeek judge; API is unaffected."""
    return [
        {
            "doc_id": hit.doc_id,
            "page": hit.page,
            "title": hit.title,
            "section": hit.section,
            "text": hit.text[:max_chars],
        }
        for hit in hits[:limit]
    ]


def build_doc_to_clusters(clusters: dict[str, list[str]]) -> dict[str, set[str]]:
    mapping: dict[str, set[str]] = defaultdict(set)
    for name, doc_ids in clusters.items():
        for doc_id in doc_ids:
            mapping[str(doc_id)].add(name)
    return dict(mapping)


def cluster_coverage(
    hits: list,
    expected_clusters: list[str],
    doc_to_clusters: dict[str, set[str]],
    k: int,
) -> float:
    if not expected_clusters:
        return 0.0
    covered = set()
    for hit in hits[:k]:
        covered.update(doc_to_clusters.get(hit.doc_id, set()))
    return round(len(covered.intersection(expected_clusters)) / len(expected_clusters), 4)


def diversity_at_k(hits: list, k: int) -> float:
    if not hits:
        return 0.0
    window = hits[:k]
    denominator = max(1, min(k, len(window)))
    return round(len({hit.doc_id for hit in window}) / denominator, 4)


def answer_cluster_coverage(
    citations: list,
    expected_clusters: list[str],
    doc_to_clusters: dict[str, set[str]],
) -> float:
    if not expected_clusters:
        return 0.0
    covered: set[str] = set()
    for citation in citations:
        covered.update(doc_to_clusters.get(citation.doc_id, set()))
    return round(len(covered.intersection(expected_clusters)) / len(expected_clusters), 4)


def claims_absence_for_eval(answer: str) -> bool:
    text = answer.strip()
    if not text:
        return False
    if NO_ANSWER_MARKER in text:
        return True
    head = text[:400].lower()
    if any(marker in head for marker in CONTRAST_MARKERS):
        return False
    return any(marker in head for marker in ABSENCE_MARKERS)


def _aggregate(rows: list[dict]) -> dict:
    payload = {
        "n": len(rows),
        "recall@5": _mean([row["recall@5"] for row in rows]),
        "recall@10": _mean([row["recall@10"] for row in rows]),
        "mrr": _mean([row["mrr"] for row in rows]),
    }
    for key in COVERAGE_KEYS:
        values = [float(row[key]) for row in rows if key in row]
        if values:
            payload[key] = _mean(values)
    return payload


async def run_eval(
    settings: Settings,
    gold_path: Path = Path("eval/gold_set.yaml"),
    ask: bool = False,
    translate: bool = False,
    planner: bool = False,
    absence: bool = True,
    limit: int | None = None,
    report_path: Path | None = None,
) -> dict:
    gold = yaml.safe_load(gold_path.read_text(encoding="utf-8"))
    clusters = gold.get("clusters") or {}
    doc_to_clusters = build_doc_to_clusters(clusters)
    service = build_service(settings)
    service.planner.enabled = planner
    previous_absence = service.settings.absence_check_enabled
    service.settings.absence_check_enabled = absence
    rows: list[dict] = []
    by_category: dict[str, list[dict]] = defaultdict(list)

    try:
        for item in gold.get("questions", [])[:limit]:
            sources = [parse_source(value) for value in item.get("expected_sources", [])]
            expected_clusters = list(item.get("expected_clusters", []))
            if translate:
                query, _ = await service.translator.to_english(item["question"])
            else:
                query = item.get("query") or item["question"]
            result = await service.search(
                query, top_k=10, translate=False, plan_question=item["question"]
            )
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
                "queries": result.queries,
                "plan_source": result.plan_source,
            }
            if expected_clusters:
                row["expected_clusters"] = expected_clusters
                row["cluster_coverage@5"] = cluster_coverage(
                    result.hits, expected_clusters, doc_to_clusters, 5
                )
                row["cluster_coverage@10"] = cluster_coverage(
                    result.hits, expected_clusters, doc_to_clusters, 10
                )
                row["diversity@10"] = diversity_at_k(result.hits, 10)
            if ask:
                answer = await service.ask(item["question"])
                row.update(
                    refused=answer.refused,
                    citation_validity=answer.citation_validity,
                    citations=[citation.label for citation in answer.citations],
                    answer=answer.answer[:400],
                    answer_full=answer.answer,
                    queries=answer.queries,
                    plan_source=answer.plan_source,
                    absence_retried=answer.absence_retried,
                    context_docs=answer.context_docs,
                    context=serialize_context(answer.context_hits),
                )
                if expected_clusters:
                    coverage = answer_cluster_coverage(
                        answer.citations, expected_clusters, doc_to_clusters
                    )
                    claimed_absence = claims_absence_for_eval(answer.answer)
                    row["answer_cluster_coverage"] = coverage
                    row["absence_false_positive"] = (
                        1.0 if (answer.refused or claimed_absence) and coverage < 1.0 else 0.0
                    )
            rows.append(row)
            if not row["expect_refusal"]:
                by_category[item["category"]].append(row)

        retrieval_rows = [row for row in rows if not row["expect_refusal"]]
        summary = _aggregate(retrieval_rows)
        if ask:
            answered = [
                row
                for row in retrieval_rows
                if not row.get("refused") and "citation_validity" in row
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
            "planner": planner,
            "absence_check": absence,
            "clusters": clusters,
            "summary": summary,
            "by_category": {
                name: _aggregate(items) for name, items in sorted(by_category.items())
            },
            "questions": rows,
        }
        if report_path is not None:
            report_path.parent.mkdir(parents=True, exist_ok=True)
            report_path.write_text(
                json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
            )
        return report
    finally:
        service.settings.absence_check_enabled = previous_absence
