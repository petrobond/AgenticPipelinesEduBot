from __future__ import annotations

from scripts.extract_terms import extract_candidates


def test_extract_candidates_finds_oracle_terms() -> None:
    chunks = [
        {
            "doc_id": "2610.23506",
            "page": 5,
            "text": "MLOps-Bench uses an oracle patch as ground truth.",
        },
        {
            "doc_id": "2605.07161",
            "page": 3,
            "text": "SREGym defines a diagnosis oracle and a mitigation oracle.",
        },
        {
            "doc_id": "2506.18951",
            "page": 16,
            "text": "Oracle Database is one of the SQL dialects.",
        },
    ]
    candidates = extract_candidates(chunks, min_df=1, top=50)
    terms = {item["term"] for item in candidates}
    assert "MLOps-Bench" in terms
    assert "SREGym" in terms
    assert "Oracle Database" in terms
    assert candidates == sorted(
        candidates, key=lambda item: (-item["df"], item["term"].lower())
    )


def test_extract_candidates_empty() -> None:
    assert extract_candidates([], min_df=1, top=10) == []
