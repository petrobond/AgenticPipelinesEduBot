from __future__ import annotations

from app.models import Hit
from eval.run_eval import hit_matches, parse_source


def make_hit(doc_id: str, page: int) -> Hit:
    return Hit(
        chunk_id=f"{doc_id}#p{page}#c0",
        doc_id=doc_id,
        title="",
        page=page,
        section="",
        text="",
        score=1.0,
    )


def test_parse_source_with_and_without_page() -> None:
    assert parse_source("arXiv:2401.12345 p.3") == ("2401.12345", 3)
    assert parse_source("arXiv:2401.12345") == ("2401.12345", None)


def test_hit_matches_page_tolerance() -> None:
    sources = [("2401.12345", 5)]
    assert hit_matches(make_hit("2401.12345", 6), sources)
    assert not hit_matches(make_hit("2401.12345", 20), sources)
    assert hit_matches(make_hit("2401.12345", 20), [("2401.12345", None)])
