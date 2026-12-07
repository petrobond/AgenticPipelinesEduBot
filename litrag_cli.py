#!/usr/bin/env python3
from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path

from app.config import Settings, get_settings
from app.ingest.build import build_index
from app.ingest.fetch import fetch_pdfs, fetch_titles, load_ids, read_manifest, write_manifest
from app.logging import configure_logging
from app.models import Hit
from app.rag.bootstrap import build_service
from app.rag.citations import extract_citations, is_valid
from app.rag.papers import KeyPaperCatalog, build_paper_catalog
from app.retrieval.index import SearchIndex
from app.storage.s3 import S3Store


def print_hits(hits: list[Hit]) -> None:
    for number, hit in enumerate(hits, start=1):
        section = f" [{hit.section}]" if hit.section else ""
        print(f"{number:2d}. {hit.score:.5f}  arXiv:{hit.doc_id} p.{hit.page}{section}")
        print(f"    {hit.snippet(240)}")


def cmd_fetch(args: argparse.Namespace, settings: Settings) -> int:
    ids = load_ids(Path(args.ids) if args.ids else settings.ids_path)
    if args.only:
        wanted = {value.strip() for value in args.only.split(",") if value.strip()}
        ids = [doc_id for doc_id in ids if doc_id in wanted]
    manifest = read_manifest(settings.index_path)
    fetch_pdfs(ids, settings.source_path, manifest, delay=args.delay, force=args.force)
    if not args.no_titles:
        for doc_id, title in fetch_titles(ids).items():
            manifest.setdefault("papers", {}).setdefault(doc_id, {})["title"] = title
    if args.upload_s3:
        s3 = S3Store(settings)
        if not s3.enabled:
            print("S3 is not configured (S3_BUCKET/S3_ACCESS_KEY/S3_SECRET_KEY)")
            return 2
        for doc_id in ids:
            path = settings.source_path / f"{doc_id}.pdf"
            if path.exists():
                key = s3.upload_file(path, doc_id)
                manifest.setdefault("papers", {}).setdefault(doc_id, {})["s3_key"] = key
    write_manifest(settings.index_path, manifest)
    papers = manifest.get("papers", {})
    present = [doc_id for doc_id in ids if (settings.source_path / f"{doc_id}.pdf").exists()]
    errors = [doc_id for doc_id in ids if papers.get(doc_id, {}).get("error")]
    print(
        json.dumps(
            {"requested": len(ids), "present": len(present), "errors": errors},
            ensure_ascii=False,
        )
    )
    return 0 if not errors else 1


def cmd_build(args: argparse.Namespace, settings: Settings) -> int:
    result = build_index(settings, dense=not args.no_dense, version=args.version)
    print(json.dumps(result.to_dict(), ensure_ascii=False, indent=2))
    return 0


def cmd_search(args: argparse.Namespace, settings: Settings) -> int:
    service = build_service(settings)
    result = asyncio.run(
        service.search(
            args.query,
            top_k=args.top_k,
            doc_id=args.doc_id,
            translate=not args.no_translate,
        )
    )
    if args.json:
        print(
            json.dumps(
                {
                    "query_en": result.query_en,
                    "translated": result.translated,
                    "took_ms": result.took_ms,
                    "hits": [hit.to_dict() for hit in result.hits],
                },
                ensure_ascii=False,
                indent=2,
            )
        )
    else:
        print(f"query_en: {result.query_en} (translated={result.translated}, {result.took_ms} ms)")
        print_hits(result.hits)
    return 0


def cmd_ask(args: argparse.Namespace, settings: Settings) -> int:
    service = build_service(settings)
    answer = asyncio.run(service.ask(args.question, top_k=args.top_k))
    if args.json:
        print(
            json.dumps(
                {
                    "answer": answer.answer,
                    "citations": [citation.to_dict() for citation in answer.citations],
                    "sources": answer.sources,
                    "refused": answer.refused,
                    "citation_validity": answer.citation_validity,
                    "model": answer.model,
                    "tokens_in": answer.tokens_in,
                    "tokens_out": answer.tokens_out,
                    "latency_ms": answer.latency_ms,
                },
                ensure_ascii=False,
                indent=2,
            )
        )
        return 0
    print(answer.answer)
    if answer.sources:
        print("\nИсточники:")
        for source in answer.sources:
            print(f"  - {source['label']} — {source['title'][:90]}")
            if source["url"]:
                print(f"    {source['url']}")
    print(
        f"\nrefused={answer.refused} citation_validity={answer.citation_validity} "
        f"model={answer.model} tokens={answer.tokens_in}/{answer.tokens_out} "
        f"latency={answer.latency_ms} ms"
    )
    return 0


def cmd_paper(args: argparse.Namespace, settings: Settings) -> int:
    service = build_service(settings)
    print(json.dumps(service.paper(args.doc_id, args.page), ensure_ascii=False, indent=2))
    return 0


def cmd_papers(args: argparse.Namespace, settings: Settings) -> int:
    index = SearchIndex.load(settings.index_path)
    key_catalog = (
        KeyPaperCatalog.load(Path(settings.key_papers_path))
        if settings.key_papers_enabled
        else KeyPaperCatalog()
    )
    entries = build_paper_catalog(
        index.documents(), key_catalog, S3Store(settings), key_only=args.key_only
    )
    payload = {
        "corpus_version": index.stats().corpus_version,
        "total": len(entries),
        "papers": [entry.to_dict() for entry in entries],
    }
    if args.json:
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        return 0
    for entry in entries:
        star = "★ " if entry.key else ""
        print(
            f"{star}arXiv:{entry.doc_id} — {entry.title} "
            f"({entry.pages} с., {entry.chunks} фр.)"
        )
        if entry.url:
            print(f"    {entry.url}")
    return 0


def cmd_stats(args: argparse.Namespace, settings: Settings) -> int:
    print(json.dumps(build_service(settings).stats(), ensure_ascii=False, indent=2))
    return 0


def cmd_eval(args: argparse.Namespace, settings: Settings) -> int:
    from eval.run_eval import run_eval

    report = asyncio.run(
        run_eval(
            settings,
            gold_path=Path(args.gold),
            ask=args.ask,
            translate=args.translate,
            planner=args.planner,
            absence=not args.no_absence,
            limit=args.limit,
            report_path=Path(args.report),
        )
    )
    print(json.dumps(report["summary"], ensure_ascii=False, indent=2))
    return 0


def cmd_check_citations(args: argparse.Namespace, settings: Settings) -> int:
    index = SearchIndex.load(settings.index_path)
    allowed = {(chunk.doc_id, chunk.page) for chunk in index.chunks}
    text = Path(args.file).read_text(encoding="utf-8")
    citations = extract_citations(text)
    invalid = [c for c in citations if not is_valid(c, allowed, tolerance=args.tolerance)]
    print(f"citations: {len(citations)}, invalid: {len(invalid)}")
    for citation in invalid:
        print(f"  - {citation.label}")
    return 1 if invalid else 0


def main() -> int:
    parser = argparse.ArgumentParser(description="litrag: corpus, index and RAG CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    fetch = sub.add_parser("fetch", help="download arXiv PDFs and titles")
    fetch.add_argument("--ids", default="")
    fetch.add_argument("--only", default="")
    fetch.add_argument("--delay", type=float, default=1.0)
    fetch.add_argument("--force", action="store_true")
    fetch.add_argument("--upload-s3", action="store_true")
    fetch.add_argument("--no-titles", action="store_true")

    build = sub.add_parser("build", help="build chunks, BM25 and dense index")
    build.add_argument("--no-dense", action="store_true")
    build.add_argument("--version", default=None)

    search = sub.add_parser("search", help="retrieval only")
    search.add_argument("query")
    search.add_argument("--top-k", type=int, default=8)
    search.add_argument("--doc-id", default=None)
    search.add_argument("--no-translate", action="store_true")
    search.add_argument("--json", action="store_true")

    ask = sub.add_parser("ask", help="full RAG answer with citations")
    ask.add_argument("question")
    ask.add_argument("--top-k", type=int, default=8)
    ask.add_argument("--json", action="store_true")

    paper = sub.add_parser("paper", help="presigned PDF link")
    paper.add_argument("doc_id")
    paper.add_argument("--page", type=int, default=0)

    papers = sub.add_parser("papers", help="corpus catalog")
    papers.add_argument("--key-only", action="store_true")
    papers.add_argument("--json", action="store_true")

    sub.add_parser("stats", help="index and usage stats")

    evaluate = sub.add_parser("eval", help="run the gold set")
    evaluate.add_argument("--gold", default="eval/gold_set.yaml")
    evaluate.add_argument("--report", default="eval/report.json")
    evaluate.add_argument("--ask", action="store_true")
    evaluate.add_argument("--translate", action="store_true")
    evaluate.add_argument("--planner", action="store_true")
    evaluate.add_argument("--no-absence", action="store_true")
    evaluate.add_argument("--limit", type=int, default=None)

    check = sub.add_parser("check-citations", help="verify citations of a markdown file")
    check.add_argument("file")
    check.add_argument("--tolerance", type=int, default=1)

    args = parser.parse_args()
    settings = get_settings()
    configure_logging(settings.log_level, settings.log_file or None)
    handlers = {
        "fetch": cmd_fetch,
        "build": cmd_build,
        "search": cmd_search,
        "ask": cmd_ask,
        "paper": cmd_paper,
        "papers": cmd_papers,
        "stats": cmd_stats,
        "eval": cmd_eval,
        "check-citations": cmd_check_citations,
    }
    return handlers[args.command](args, settings)


if __name__ == "__main__":
    sys.exit(main())
