from __future__ import annotations

import re
from collections import Counter

from app.models import Chunk, text_hash

ARXIV_STAMP_RE = re.compile(r"^arxiv:\d{4}\.\d{4,5}(v\d+)?\s*(\[[^\]]*\])?\s*.*$", re.IGNORECASE)
PAGE_NO_RE = re.compile(r"^\d{1,4}$")
NUMBERED_HEADING_RE = re.compile(r"^\d{1,2}(\.\d{1,2}){0,2}\.?\s+[A-Z][A-Za-z0-9 ,:/\-]{2,80}$")
SENTENCE_END = (". ", "? ", "! ", "; ")
SKIP_SECTIONS = {"references", "bibliography", "acknowledgments", "acknowledgements"}


def section_key(value: str) -> str:
    return re.sub(r"[^a-z]", "", value.lower())
MIN_PAGE_CHARS = 200


def detect_boilerplate(pages: list[str], threshold: float = 0.3) -> frozenset[str]:
    """Short lines repeated on many pages are running headers/footers."""
    counter: Counter[str] = Counter()
    for page in pages:
        seen = {
            " ".join(line.split())
            for line in page.splitlines()
            if 4 <= len(line.strip()) <= 80
        }
        counter.update(seen)
    if not pages:
        return frozenset()
    limit = max(3, int(len(pages) * threshold))
    return frozenset(line for line, count in counter.items() if count >= limit)


def is_heading(line: str) -> bool:
    value = " ".join(line.split())
    if not 4 <= len(value) <= 90 or value.endswith((".", ",", ";")):
        return False
    words = value.split()
    if len(words) > 12:
        return False
    if NUMBERED_HEADING_RE.match(value):
        return True
    lowered = value.lower()
    if lowered.startswith(("appendix", "references", "bibliography")):
        return True
    if any(char.isdigit() for char in value):
        return False
    letters = [char for char in value if char.isalpha()]
    return bool(
        len(words) <= 10
        and len(letters) >= 4
        and sum(char.isupper() for char in letters) / len(letters) > 0.9
    )


def clean_page(text: str, boilerplate: frozenset[str] = frozenset()) -> str:
    lines: list[str] = []
    pending_hyphen = False
    for raw in text.splitlines():
        line = " ".join(raw.split())
        if not line:
            continue
        if ARXIV_STAMP_RE.match(line) or PAGE_NO_RE.match(line) or line in boilerplate:
            continue
        if len(line) < 2:
            continue
        if pending_hyphen and lines and line[0].islower():
            lines[-1] = lines[-1][:-1] + line
        else:
            lines.append(line)
        pending_hyphen = line.endswith("-") and len(line) > 2
    return " ".join(lines).strip()


def page_section(text: str, current: str) -> str:
    section = current
    for raw in text.splitlines():
        line = " ".join(raw.split())
        if section_key(line) in SKIP_SECTIONS:
            return line
        if is_heading(line):
            section = line
    return section


def split_text(text: str, size: int, overlap: int) -> list[str]:
    """Split into windows of at most `size` chars, preferring sentence boundaries."""
    if len(text) <= size:
        return [text] if text.strip() else []
    chunks: list[str] = []
    start = 0
    while start < len(text):
        end = min(start + size, len(text))
        if end < len(text):
            window = text[start:end]
            cut = max(window.rfind(marker) for marker in SENTENCE_END)
            if cut > int(size * 0.55):
                end = start + cut + 1
        piece = text[start:end].strip()
        if piece:
            chunks.append(piece)
        if end >= len(text):
            break
        start = max(end - overlap, start + 1)
    return chunks


def chunk_pages(
    doc_id: str,
    title: str,
    pages: list[str],
    size: int = 1200,
    overlap: int = 150,
    corpus_version: str = "",
    seen_hashes: set[str] | None = None,
) -> list[Chunk]:
    """Create page-anchored chunks; chunk ids are `{doc_id}#p{page}#c{n}`."""
    boilerplate = detect_boilerplate(pages)
    seen = seen_hashes if seen_hashes is not None else set()
    chunks: list[Chunk] = []
    section = ""
    for page_no, raw_page in enumerate(pages, start=1):
        section = page_section(raw_page, section)
        if section_key(section) in SKIP_SECTIONS:
            continue
        text = clean_page(raw_page, boilerplate)
        if len(text) < MIN_PAGE_CHARS:
            continue
        for index, piece in enumerate(split_text(text, size, overlap)):
            digest = text_hash(piece)
            if digest in seen:
                continue
            seen.add(digest)
            chunks.append(
                Chunk(
                    chunk_id=f"{doc_id}#p{page_no}#c{index}",
                    doc_id=doc_id,
                    title=title,
                    page=page_no,
                    section=section,
                    text=piece,
                    text_hash=digest,
                    corpus_version=corpus_version,
                )
            )
    return chunks
