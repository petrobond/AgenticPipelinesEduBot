#!/usr/bin/env python3
"""Export the corpus catalog to a markdown snapshot.

The primary channel for the supervisor is the Telegram bot (`/papers`);
this script keeps an internal/backup copy generated from the same index.
"""
from __future__ import annotations

import argparse
from pathlib import Path

from app.config import get_settings
from app.logging import configure_logging
from app.rag.papers import KeyPaperCatalog, build_paper_catalog
from app.retrieval.index import SearchIndex
from app.storage.s3 import S3Store
from bot.formatting import format_papers_markdown


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="sources-export.md")
    parser.add_argument("--key-only", action="store_true")
    parser.add_argument("--no-links", action="store_true")
    args = parser.parse_args()

    settings = get_settings()
    configure_logging(settings.log_level)
    index = SearchIndex.load(settings.index_path)
    key_catalog = (
        KeyPaperCatalog.load(Path(settings.key_papers_path))
        if settings.key_papers_enabled
        else KeyPaperCatalog()
    )
    s3 = None if args.no_links else S3Store(settings)
    entries = build_paper_catalog(
        index.documents(), key_catalog, s3, key_only=args.key_only
    )
    data = {
        "corpus_version": index.stats().corpus_version,
        "total": len(entries),
        "papers": [entry.to_dict() for entry in entries],
    }
    path = Path(args.out)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(format_papers_markdown(data), encoding="utf-8")
    print(f"written: {path} ({len(entries)} papers)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
