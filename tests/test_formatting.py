from __future__ import annotations

from bot.formatting import (
    format_answer,
    format_hits,
    format_papers,
    format_papers_markdown,
    split_message,
)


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


def papers_payload() -> dict:
    return {
        "corpus_version": "test-r1",
        "total": 2,
        "papers": [
            {
                "doc_id": "1702.00820",
                "title": "HoloClean",
                "chunks": 62,
                "pages": 11,
                "url": "https://example.com/1702.00820.pdf",
                "key": False,
                "role": "",
                "why": "",
            },
            {
                "doc_id": "2610.02363",
                "title": "ArrivalBench",
                "chunks": 96,
                "pages": 18,
                "url": "https://example.com/2610.02363.pdf",
                "key": True,
                "role": "core",
                "why": "replay oracle",
            },
        ],
    }


def test_format_papers_compact() -> None:
    text = format_papers(papers_payload())
    assert "Источники" in text
    assert "1702.00820" in text
    assert "2610.02363" in text
    assert "★" in text
    assert "<a href" not in text
    assert "/papers key" in text
    assert "11 с." in text
    assert "62 фр." in text


def test_format_papers_links_and_why() -> None:
    text = format_papers(papers_payload(), links=True)
    assert '<a href="https://example.com/2610.02363.pdf">arXiv:2610.02363</a>' in text
    assert "<i>replay oracle</i>" in text
    assert "полный список" not in text


def test_format_papers_arxiv_links() -> None:
    text = format_papers(papers_payload(), links=True, arxiv_links=True)
    assert '<a href="https://arxiv.org/pdf/2610.02363">arXiv:2610.02363</a>' in text
    assert "example.com" not in text


def test_format_papers_escapes_html() -> None:
    data = papers_payload()
    data["papers"][0]["title"] = "safe <script>alert(1)</script>"
    text = format_papers(data)
    assert "<script>" not in text
    assert "&lt;script&gt;" in text


def test_format_papers_markdown() -> None:
    text = format_papers_markdown(papers_payload())
    assert text.startswith("# litrag: источники (2)")
    assert "## Ключевые" in text
    assert "## Все статьи" in text
    assert "[arXiv:2610.02363](https://example.com/2610.02363.pdf)" in text
    assert "  - replay oracle" in text


def test_format_papers_split_keeps_limit() -> None:
    data = papers_payload()
    data["total"] = 55
    data["papers"] = [
        {
            "doc_id": f"2601.{index:05d}",
            "title": "Title " + "x" * 80,
            "chunks": 10,
            "pages": 10,
            "url": "",
            "key": False,
            "role": "",
            "why": "",
        }
        for index in range(55)
    ]
    text = format_papers(data)
    parts = split_message(text)
    assert len(parts) > 1
    assert all(len(part) <= 3900 for part in parts)
    assert sum(part.count("arXiv:") for part in parts) == 55
