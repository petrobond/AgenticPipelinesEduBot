#!/usr/bin/env python3
"""Batch questions -> one markdown file with answers, citations and PDF links.

Used to prepare the supervisor letter: every claim must carry [arXiv:ID p.N].
"""
from __future__ import annotations

import argparse
import asyncio
from datetime import UTC, datetime
from pathlib import Path

from app.config import get_settings
from app.logging import configure_logging
from app.rag.bootstrap import build_service

DEFAULT_QUESTIONS = [
    "Как в литературе проверяют, что автоматический ремонт пайплайна действительно сработал?",
    "Какие работы используют sandbox и инъекции отказов для проверки контура self-healing?",
    "Что известно про контракты данных и дрейф схемы как объект автоматического ремонта?",
    "Где обсуждаются blast radius, ложный ремонт и цена ошибки агента?",
    "Какие политики автономности и участия человека предлагаются для агентов восстановления?",
    "Как измеряют MTTR и другие метрики восстановления пайплайнов?",
]


async def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="sources-export.md")
    parser.add_argument("--question", action="append", default=[])
    parser.add_argument("--top-k", type=int, default=6)
    args = parser.parse_args()

    settings = get_settings()
    configure_logging(settings.log_level)
    service = build_service(settings)
    questions = args.question or DEFAULT_QUESTIONS

    lines = [
        "# litrag: подборка источников",
        "",
        f"Сгенерировано: {datetime.now(UTC).isoformat(timespec='seconds')}",
        f"Версия корпуса: {service.index_stats().corpus_version}",
        "",
    ]
    for number, question in enumerate(questions, start=1):
        answer = await service.ask(question, top_k=args.top_k)
        lines += [f"## {number}. {question}", "", answer.answer, ""]
        if answer.sources:
            lines.append("**Источники**")
            for source in answer.sources:
                url = source.get("url") or ""
                label = source["label"]
                title = source.get("title", "")
                lines.append(
                    f"- [{label}]({url}) — {title}" if url else f"- {label} — {title}"
                )
            lines.append("")
        lines.append(
            f"_refused={answer.refused}, citation_validity={answer.citation_validity}, "
            f"model={answer.model}, latency={answer.latency_ms} ms_"
        )
        lines.append("")

    path = Path(args.out)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")
    print(f"written: {path} ({len(questions)} questions)")
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
