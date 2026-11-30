#!/usr/bin/env python3
"""Offline term-candidate extraction for curating corpus/terms.yaml.

This script is intentionally not used at runtime: it produces a review file only.
"""
from __future__ import annotations

import argparse
import json
import re
from datetime import UTC, datetime
from pathlib import Path

ACRONYM_RE = re.compile(r"\b[A-Z]{2,8}\b")
MIXED_RE = re.compile(r"\b[A-Z][A-Za-z0-9]{2,}\b")
PHRASE_RE = re.compile(r"\b[A-Z][A-Za-z0-9]*(?:[- ][A-Z][A-Za-z0-9]*){1,3}\b")
TOKEN_RE = re.compile(r"[a-z][a-z\-]{2,}")
STOPWORDS = {
    "the", "and", "for", "with", "that", "this", "from", "were", "have", "which",
    "their", "there", "these", "would", "could", "should", "when", "where", "what",
    "also", "than", "then", "they", "them", "into", "over", "under", "about",
    "more", "most", "such", "only", "other", "some", "each", "both", "does",
    "been", "being", "because", "while", "after", "before", "between", "through",
    "during", "without", "within", "using", "used", "use", "can", "may", "not",
    "are", "was", "has", "had", "its", "it", "as", "at", "by", "in",
    "of", "on", "or", "to", "an", "we", "our", "you", "your", "all", "any",
}


def _matches(text: str) -> set[str]:
    found: set[str] = set()
    for pattern in (ACRONYM_RE, MIXED_RE, PHRASE_RE):
        for match in pattern.finditer(text):
            term = " ".join(match.group(0).split())
            if 2 <= len(term) <= 60 and term.lower() not in STOPWORDS:
                found.add(term)
    tokens = [token for token in TOKEN_RE.findall(text.lower()) if token not in STOPWORDS]
    for token in tokens:
        if len(token) >= 4:
            found.add(token)
    for size in (2, 3):
        for index in range(len(tokens) - size + 1):
            phrase = " ".join(tokens[index : index + size])
            if len(phrase) >= 6:
                found.add(phrase)
    return found


def _snippet(text: str, term: str, width: int = 120) -> str:
    lowered = text.lower()
    position = lowered.find(term.lower())
    if position < 0:
        return " ".join(text.split())[:width]
    start = max(0, position - width // 2)
    end = min(len(text), position + len(term) + width // 2)
    return " ".join(text[start:end].split())


def extract_candidates(
    chunks: list[dict],
    min_df: int = 3,
    top: int = 200,
    focus: str = "",
) -> list[dict]:
    stats: dict[str, dict] = {}
    for chunk in chunks:
        text = str(chunk.get("text", ""))
        doc_id = str(chunk.get("doc_id", ""))
        page = int(chunk.get("page", 0) or 0)
        for term in _matches(text):
            key = term.lower()
            item = stats.setdefault(
                key,
                {"term": term, "count": 0, "docs": set(), "pages": set(), "examples": []},
            )
            if term != term.lower() and item["term"] == item["term"].lower():
                item["term"] = term
            item["count"] += 1
            item["docs"].add(doc_id)
            item["pages"].add(page)
            if len(item["examples"]) < 2:
                item["examples"].append(
                    {"doc_id": doc_id, "page": page, "snippet": _snippet(text, term)}
                )
    rows: list[dict] = []
    needle = focus.lower().strip()
    for item in stats.values():
        if len(item["docs"]) < min_df:
            continue
        if needle and needle not in item["term"].lower():
            continue
        rows.append(
            {
                "term": item["term"],
                "count": item["count"],
                "df": len(item["docs"]),
                "docs": sorted(item["docs"]),
                "pages": sorted(item["pages"]),
                "examples": item["examples"],
            }
        )
    rows.sort(key=lambda row: (-row["df"], row["term"].lower()))
    return rows[:top]


def iter_chunks(path: Path):
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def main() -> int:
    parser = argparse.ArgumentParser(description="Extract corpus term candidates")
    parser.add_argument("--chunks", default="data/index/chunks.jsonl")
    parser.add_argument("--out", default="data/index/term_candidates.json")
    parser.add_argument("--min-df", type=int, default=3)
    parser.add_argument("--top", type=int, default=200)
    parser.add_argument("--focus", default="", help="only candidates containing this substring")
    args = parser.parse_args()
    chunks = list(iter_chunks(Path(args.chunks)))
    rows = extract_candidates(
        chunks, min_df=args.min_df, top=args.top, focus=args.focus
    )
    payload = {
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "chunks": len(chunks),
        "min_df": args.min_df,
        "top": args.top,
        "focus": args.focus,
        "candidates": rows,
    }
    path = Path(args.out)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"written: {path} ({len(rows)} candidates from {len(chunks)} chunks)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
