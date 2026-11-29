from __future__ import annotations

import re

TOKEN_RE = re.compile(r"[a-z0-9][a-z0-9\-]{2,}")

STOPWORDS = frozenset(  # noqa: SIM905 - word list is easier to read as text
    ["a", "an", "the", "and", "or", "of", "to", "in", "for", "on", "with", "by", "as", "at", "from", "into", "over", "under", "between", "during", "is", "are", "was", "were", "be", "been", "being", "am", "do", "does", "did", "doing", "have", "has", "had", "having", "this", "that", "these", "those", "it", "its", "their", "our", "your", "we", "they", "he", "she", "them", "us", "i", "you", "not", "no", "nor", "can", "could", "may", "might", "must", "shall", "should", "will", "would", "than", "then", "which", "who", "whom", "whose", "what", "when", "where", "why", "how", "all", "any", "both", "each", "few", "more", "most", "other", "some", "such", "own", "same", "so", "too", "very", "s", "t", "don", "now", "up", "down", "out", "off", "again", "further", "once", "here", "there", "about", "above", "below"]
)


def tokenize(text: str) -> list[str]:
    """Lowercase word tokens, length >= 3, English stopwords removed."""
    return [token for token in TOKEN_RE.findall(text.lower()) if token not in STOPWORDS]
