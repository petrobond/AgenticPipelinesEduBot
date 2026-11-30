from __future__ import annotations

import re

from app.rag.prompts import NO_ANSWER_MARKER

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
CONTRAST_MARKERS = (
    "однако",
    "но ",
    "при этом",
    "тем не менее",
    "с другой стороны",
    "although",
    "however",
)
TOKEN_RE = re.compile(r"[A-Za-z][A-Za-z0-9\-]{3,}")
RU_STOPWORDS = {
    "какие", "какой", "какая", "каких", "что", "где", "как", "для", "или", "при",
    "это", "есть", "быть", "может", "про", "над", "под", "без", "через", "между",
    "также", "только", "если", "чтобы", "чем", "тем", "все", "ещё", "еще", "уже",
    "их", "его", "её", "ее", "они", "она", "оно", "мы", "вы", "литературе",
    "предлагаются", "используют", "обсуждаются", "измеряют", "проверяют", "работы",
}


def claims_absence(answer: str) -> bool:
    """True if the answer claims the topic is absent (without contrast caveats)."""
    text = answer.strip()
    if not text:
        return False
    if NO_ANSWER_MARKER in text:
        return True
    head = text[:400].lower()
    if any(marker in head for marker in CONTRAST_MARKERS):
        return False
    return any(marker in head for marker in ABSENCE_MARKERS)


def build_probe_query(question: str, primary_query: str, max_terms: int = 6) -> str:
    """Primary EN query plus distinctive ASCII terms from the original question."""
    parts = [primary_query.strip()]
    seen = {part.lower() for part in parts}
    for token in TOKEN_RE.findall(question):
        lowered = token.lower()
        if lowered in RU_STOPWORDS or lowered in seen:
            continue
        seen.add(lowered)
        parts.append(token)
        if len(parts) - 1 >= max_terms:
            break
    return " ".join(parts).strip()


_REPLACEMENTS = (
    (re.compile(r"\bне обсуждается\b", re.IGNORECASE), "в найденных фрагментах не обсуждается"),
    (re.compile(r"\bне рассматривается\b", re.IGNORECASE), "в найденных фрагментах не рассматривается"),
    (re.compile(r"\bне описано\b", re.IGNORECASE), "в найденных фрагментах не описано"),
    (re.compile(r"\bне описан\b", re.IGNORECASE), "в найденных фрагментах не описан"),
    (re.compile(r"\bnot discussed\b", re.IGNORECASE), "not discussed in the retrieved fragments"),
    (re.compile(r"\bnot covered\b", re.IGNORECASE), "not covered in the retrieved fragments"),
)


def sanitize_absence(answer: str) -> str:
    """Replace over-broad absence claims with scope-limited wording."""
    text = answer
    for pattern, replacement in _REPLACEMENTS:
        text = pattern.sub(replacement, text)
    text = re.sub(r"(в найденных фрагментах\s+){2,}", "в найденных фрагментах ", text, flags=re.IGNORECASE)
    return text


def is_pure_absence(answer: str) -> bool:
    """True when the answer starts with an absence claim before any citation."""
    text = answer.strip()
    if not text:
        return False
    citation_pos = text.find("[arXiv:")
    if NO_ANSWER_MARKER in text:
        marker_pos = text.find(NO_ANSWER_MARKER)
        return citation_pos == -1 or citation_pos > marker_pos
    lowered = text.lower()
    positions = [lowered.find(marker) for marker in ABSENCE_MARKERS if marker in lowered]
    if not positions:
        return False
    marker_pos = min(positions)
    return marker_pos < 200 and (citation_pos == -1 or citation_pos > marker_pos)
