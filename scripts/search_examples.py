#!/usr/bin/env python3
"""Run control queries against the index and write a markdown report."""
from __future__ import annotations

import argparse
import asyncio
from pathlib import Path

from app.config import get_settings
from app.logging import configure_logging
from app.rag.bootstrap import build_service

QUERIES = [
    "verification that automated pipeline repair actually worked",
    "sandbox fault injection for self-healing infrastructure",
    "data contracts and schema drift repair",
    "blast radius and false repair of autonomous agents",
    "MTTR measurement for pipeline incident recovery",
]


async def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="docs/reference/search_examples.md")
    parser.add_argument("--top-k", type=int, default=8)
    args = parser.parse_args()

    settings = get_settings()
    configure_logging(settings.log_level)
    service = build_service(settings)
    stats = service.index_stats()

    lines = [
        "# Контрольные запросы к индексу",
        "",
        f"Версия корпуса: `{stats.corpus_version}`, статей: {stats.docs}, "
        f"чанков: {stats.chunks}, векторов: {stats.dense_vectors}.",
        "",
    ]
    for query in QUERIES:
        result = await service.search(query, top_k=args.top_k, translate=False)
        lines += [f"## {query}", "", f"`query_en`: {result.query_en} · {result.took_ms} мс", ""]
        lines.append("| # | score | статья | стр. | раздел | фрагмент |")
        lines.append("|---|---|---|---|---|---|")
        for number, hit in enumerate(result.hits, start=1):
            section = (hit.section or "").replace("|", "/")[:40]
            snippet = hit.snippet(160).replace("|", "/")
            lines.append(
                f"| {number} | {hit.score:.4f} | {hit.doc_id} | {hit.page} | {section} | {snippet} |"
            )
        lines.append("")

    path = Path(args.out)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")
    print(f"written: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
