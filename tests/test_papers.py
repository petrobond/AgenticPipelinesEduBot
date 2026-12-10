from __future__ import annotations

from pathlib import Path

import yaml

from app.rag.papers import (
    KeyPaper,
    KeyPaperCatalog,
    build_paper_catalog,
    validate_key_papers,
)
from app.retrieval.index import DocumentInfo


class FakeS3:
    enabled = True

    def url_for(self, doc_id: str) -> str:
        return f"https://example.com/{doc_id}.pdf"


class BrokenS3:
    enabled = True

    def url_for(self, doc_id: str) -> str:
        raise RuntimeError("boom")


def payload(papers: list[dict]) -> dict:
    return {"version": 1, "papers": papers}


def test_validate_key_papers_accepts_valid_payload() -> None:
    data = payload(
        [
            {"doc_id": "2610.02363", "role": "core", "why": "oracle"},
            {"doc_id": "2609.33023", "role": "supporting", "why": "budget"},
        ]
    )
    assert validate_key_papers(data) == []


def test_validate_key_papers_reports_errors() -> None:
    assert validate_key_papers({}) == ["papers must be a non-empty list"]
    assert validate_key_papers({"papers": []}) == ["papers must be a non-empty list"]
    errors = validate_key_papers(
        payload(
            [
                {"doc_id": "bad", "role": "core", "why": "x"},
                {"doc_id": "2610.02363", "role": "unknown", "why": "x"},
                {"doc_id": "2610.02363", "role": "core", "why": " "},
                {"doc_id": "2610.02363", "role": "core", "why": "x"},
            ]
        )
    )
    assert any("doc_id" in error for error in errors)
    assert any("role" in error for error in errors)
    assert any("why" in error for error in errors)
    assert any("duplicate" in error for error in errors)


def test_key_paper_catalog_load_missing_file(tmp_path: Path) -> None:
    catalog = KeyPaperCatalog.load(tmp_path / "missing.yaml")
    assert len(catalog) == 0
    assert list(catalog) == []


def test_key_paper_catalog_load_invalid_yaml(tmp_path: Path) -> None:
    path = tmp_path / "bad.yaml"
    path.write_text("papers: [", encoding="utf-8")
    catalog = KeyPaperCatalog.load(path)
    assert len(catalog) == 0


def test_key_paper_catalog_load_valid_file(tmp_path: Path) -> None:
    path = tmp_path / "key_papers.yaml"
    path.write_text(
        yaml.safe_dump(
            payload(
                [
                    {"doc_id": "2610.02363", "role": "core", "why": "oracle"},
                    {"doc_id": "2609.33023", "role": "supporting", "why": "budget"},
                ]
            ),
            allow_unicode=True,
        ),
        encoding="utf-8",
    )
    catalog = KeyPaperCatalog.load(path)
    assert len(catalog) == 2
    assert [paper.doc_id for paper in catalog] == ["2610.02363", "2609.33023"]
    assert catalog.get("2610.02363") == KeyPaper("2610.02363", "core", "oracle")
    assert catalog.get("missing") is None


def test_build_paper_catalog_merges_and_sorts() -> None:
    documents = [
        DocumentInfo("2610.02363", "ArrivalBench", 96, 18),
        DocumentInfo("1702.00820", "", 62, 11),
        DocumentInfo("2512.23737", "Governing", 50, 14),
    ]
    key_catalog = KeyPaperCatalog(
        [
            KeyPaper("2610.02363", "core", "oracle"),
            KeyPaper("2609.33023", "supporting", "missing in index"),
        ]
    )
    entries = build_paper_catalog(documents, key_catalog, FakeS3())
    assert [entry.doc_id for entry in entries] == [
        "1702.00820",
        "2512.23737",
        "2610.02363",
    ]
    by_id = {entry.doc_id: entry for entry in entries}
    assert by_id["1702.00820"].title == "arXiv:1702.00820"
    assert by_id["1702.00820"].url == "https://example.com/1702.00820.pdf"
    assert by_id["2610.02363"].key is True
    assert by_id["2610.02363"].role == "core"
    assert by_id["2610.02363"].why == "oracle"
    assert by_id["2512.23737"].key is False


def test_build_paper_catalog_key_only_keeps_yaml_order_and_skips_missing() -> None:
    documents = [
        DocumentInfo("2512.23737", "Governing", 50, 14),
        DocumentInfo("2610.02363", "ArrivalBench", 96, 18),
    ]
    key_catalog = KeyPaperCatalog(
        [
            KeyPaper("2609.33023", "supporting", "missing"),
            KeyPaper("2610.02363", "core", "oracle"),
            KeyPaper("2512.23737", "supporting", "policy"),
        ]
    )
    entries = build_paper_catalog(documents, key_catalog, FakeS3(), key_only=True)
    assert [entry.doc_id for entry in entries] == ["2610.02363", "2512.23737"]
    assert all(entry.key for entry in entries)


def test_build_paper_catalog_empty_key_only() -> None:
    documents = [DocumentInfo("2610.02363", "ArrivalBench", 96, 18)]
    assert build_paper_catalog(documents, KeyPaperCatalog(), FakeS3(), key_only=True) == []


def test_build_paper_catalog_presign_failure_is_safe() -> None:
    documents = [DocumentInfo("2610.02363", "ArrivalBench", 96, 18)]
    entries = build_paper_catalog(documents, KeyPaperCatalog(), BrokenS3())
    assert entries[0].url == ""


def test_repository_key_catalog_has_expected_papers() -> None:
    catalog = KeyPaperCatalog.load(Path("corpus/key_papers.yaml"))
    assert [paper.doc_id for paper in catalog] == [
        "2610.02363",
        "2608.01955",
        "2603.29399",
    ]
