from __future__ import annotations

from bot.formatting import format_answer, format_hits, split_message


def test_split_message_keeps_limit() -> None:
    text = "\n".join(f"line {index} " + "x" * 80 for index in range(200))
    parts = split_message(text, limit=3900)
    assert len(parts) > 1
    assert all(len(part) <= 3900 for part in parts)
    assert sum(len(part) for part in parts) >= len(text) - 2 * len(parts)


def test_format_answer_escapes_html() -> None:
    data = {
        "answer": "safe <script>alert(1)</script>",
        "sources": [
            {"label": "arXiv:2401.12345 p.3", "title": "T", "url": "https://x/y?a=1&b=2"}
        ],
        "citation_validity": 1.0,
        "latency_ms": 120,
    }
    text = format_answer(data)
    assert "<script>" not in text
    assert "&lt;script&gt;" in text
    assert "arXiv:2401.12345 p.3" in text
    assert "100%" in text


def test_format_hits() -> None:
    data = {
        "query_en": "self-healing pipelines",
        "hits": [
            {
                "doc_id": "2608.01955",
                "page": 4,
                "section": "3. Method",
                "score": 0.5,
                "snippet": "text",
                "title": "Agentic Self-Healing",
            }
        ],
    }
    text = format_hits(data)
    assert "arXiv:2608.01955" in text
    assert "3. Method" in text
