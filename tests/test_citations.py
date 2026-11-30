from __future__ import annotations

from app.models import Hit
from app.rag.citations import extract_citations, validate_answer


def make_hit(doc_id: str, page: int) -> Hit:
    return Hit(
        chunk_id=f"{doc_id}#p{page}#c0",
        doc_id=doc_id,
        title="T",
        page=page,
        section="",
        text="text",
        score=1.0,
    )


def test_extract_citations() -> None:
    text = "First [arXiv:2401.12345 p.3], then [arXiv:2608.01955 p.12]."
    citations = extract_citations(text)
    assert [(c.doc_id, c.page) for c in citations] == [("2401.12345", 3), ("2608.01955", 12)]


def test_invalid_citation_is_removed() -> None:
    hits = [make_hit("2401.12345", 3)]
    answer = "Fact [arXiv:2401.12345 p.3] and invented [arXiv:9999.99999 p.7]."
    cleaned, valid, invalid = validate_answer(answer, hits)
    assert "9999.99999" not in cleaned
    assert [c.doc_id for c in valid] == ["2401.12345"]
    assert [c.doc_id for c in invalid] == ["9999.99999"]


def test_page_tolerance() -> None:
    hits = [make_hit("2401.12345", 3)]
    cleaned, valid, invalid = validate_answer("X [arXiv:2401.12345 p.4]", hits, tolerance=1)
    assert valid and not invalid
    assert "2401.12345" in cleaned


def test_duplicate_citations_are_deduped() -> None:
    hits = [make_hit("2401.12345", 3)]
    _, valid, _ = validate_answer("[arXiv:2401.12345 p.3] [arXiv:2401.12345 p.3]", hits)
    assert len(valid) == 1


def test_variant_citation_is_normalized() -> None:
    hits = [make_hit("2401.12345", 3)]
    for variant in ("[arXiv:2401.12345, p.3]", "[arXiv: 2401.12345, page 3]"):
        cleaned, valid, invalid = validate_answer(variant, hits)
        assert valid, variant
        assert not invalid, variant
        assert "[arXiv:2401.12345 p.3]" in cleaned


def test_grouped_citations_are_expanded() -> None:
    hits = [make_hit("2401.12345", 3), make_hit("2608.01955", 7)]
    answer = "Факт [arXiv:2401.12345 p.3, arXiv:2608.01955 p.7]."
    cleaned, valid, invalid = validate_answer(answer, hits)
    assert len(valid) == 2
    assert not invalid
    assert "[arXiv:2401.12345 p.3]" in cleaned and "[arXiv:2608.01955 p.7]" in cleaned


def test_multi_page_citation_is_expanded() -> None:
    hits = [make_hit("2606.27154", 1), make_hit("2606.27154", 9)]
    cleaned, valid, invalid = validate_answer("[arXiv:2606.27154 p.1, p.9]", hits)
    assert len(valid) == 2
    assert not invalid
    assert "[arXiv:2606.27154 p.1]" in cleaned
    assert "[arXiv:2606.27154 p.9]" in cleaned
