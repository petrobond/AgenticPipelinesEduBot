from __future__ import annotations

import re

from app.models import Citation, Hit

CITATION_RE = re.compile(r"\[arXiv:(\d{4}\.\d{4,5})\s+p\.(\d+)\]")
MULTI_PAGE_RE = re.compile(
    r"\[\s*arXiv\s*:?\s*(\d{4}\.\d{4,5})\s*((?:[,;]?\s*p\.?\s*\d+)+)\s*\]",
    re.IGNORECASE,
)
GROUPED_RE = re.compile(
    r"\[\s*((?:arXiv:\s*\d{4}\.\d{4,5}\s*p\.?\s*\d+\s*[,;]?\s*)+)\]", re.IGNORECASE
)
CITATION_VARIANTS_RE = re.compile(
    r"\[\s*arXiv\s*:?\s*(\d{4}\.\d{4,5})\s*[,;]?\s*(?:p\.?|page)\s*(\d+)\s*\]",
    re.IGNORECASE,
)


def normalize_citations(text: str) -> str:
    """Expand grouped citations and rewrite variants to `[arXiv:ID p.N]`."""
    def expand_pages(match: re.Match[str]) -> str:
        doc_id = match.group(1)
        pages = re.findall(r"p\.?\s*(\d+)", match.group(2), re.IGNORECASE)
        return " ".join(f"[arXiv:{doc_id} p.{int(page)}]" for page in pages)

    def expand(match: re.Match[str]) -> str:
        items = re.findall(
            r"arXiv:\s*(\d{4}\.\d{4,5})\s*p\.?\s*(\d+)", match.group(1), re.IGNORECASE
        )
        return " ".join(f"[arXiv:{doc_id} p.{int(page)}]" for doc_id, page in items)

    expanded = MULTI_PAGE_RE.sub(expand_pages, text)
    expanded = GROUPED_RE.sub(expand, expanded)
    return CITATION_VARIANTS_RE.sub(
        lambda match: f"[arXiv:{match.group(1)} p.{int(match.group(2))}]", expanded
    )


def extract_citations(text: str) -> list[Citation]:
    return [
        Citation(doc_id=match.group(1), page=int(match.group(2)))
        for match in CITATION_RE.finditer(normalize_citations(text))
    ]


def is_valid(citation: Citation, allowed: set[tuple[str, int]], tolerance: int = 1) -> bool:
    if (citation.doc_id, citation.page) in allowed:
        return True
    return any(
        doc_id == citation.doc_id and abs(page - citation.page) <= tolerance
        for doc_id, page in allowed
    )


def validate_answer(
    answer: str, hits: list[Hit], tolerance: int = 1
) -> tuple[str, list[Citation], list[Citation]]:
    """Remove citations that do not point to a retrieved page; return valid/invalid lists."""
    answer = normalize_citations(answer)
    allowed = {(hit.doc_id, hit.page) for hit in hits}
    valid: list[Citation] = []
    invalid: list[Citation] = []

    def replace(match: re.Match[str]) -> str:
        citation = Citation(doc_id=match.group(1), page=int(match.group(2)))
        if is_valid(citation, allowed, tolerance=tolerance):
            valid.append(citation)
            return match.group(0)
        invalid.append(citation)
        return ""

    cleaned = CITATION_RE.sub(replace, answer)
    cleaned = re.sub(r"[ \t]{2,}", " ", cleaned)
    cleaned = re.sub(r"\s+([.,;:!?])", r"\1", cleaned).strip()
    return cleaned, _dedupe(valid), _dedupe(invalid)


def _dedupe(citations: list[Citation]) -> list[Citation]:
    seen: set[tuple[str, int]] = set()
    result: list[Citation] = []
    for citation in citations:
        key = (citation.doc_id, citation.page)
        if key not in seen:
            seen.add(key)
            result.append(citation)
    return result


def unique_citations(citations: list[Citation]) -> list[Citation]:
    return _dedupe(citations)
