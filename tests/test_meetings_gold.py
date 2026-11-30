from __future__ import annotations

from pathlib import Path

import yaml

from eval.run_eval import parse_source

ROOT = Path(__file__).resolve().parents[1]
ALLOWED_MEETING_CATEGORIES = {"verification", "contracts", "risk", "autonomy", "metrics"}


def load(name: str) -> dict:
    return yaml.safe_load((ROOT / "eval" / name).read_text(encoding="utf-8"))


def corpus_ids() -> set[str]:
    lines = (ROOT / "corpus" / "ids.txt").read_text(encoding="utf-8").splitlines()
    return {line.strip() for line in lines if line.strip() and not line.startswith("#")}


def test_meetings_gold_shape() -> None:
    gold = load("gold_set_meetings.yaml")
    questions = gold["questions"]
    assert [item["id"] for item in questions] == ["M01", "M02", "M03", "M04", "M05", "M06"]
    assert all(item["category"] in ALLOWED_MEETING_CATEGORIES for item in questions)
    assert all(item.get("query") for item in questions)
    assert all(len(item.get("must_cover", [])) >= 3 for item in questions)
    assert all(item.get("expected_clusters") for item in questions)


def test_meetings_sources_and_clusters_exist() -> None:
    gold = load("gold_set_meetings.yaml")
    ids = corpus_ids()
    clusters = gold["clusters"]
    for item in gold["questions"]:
        for source in item["expected_sources"]:
            doc_id, page = parse_source(source)
            assert doc_id in ids, f"{item['id']}: {doc_id} not in corpus"
            assert page is not None and 1 <= page <= 200
        for cluster in item["expected_clusters"]:
            assert cluster in clusters, f"{item['id']}: unknown cluster {cluster}"
    for name, doc_ids in clusters.items():
        for doc_id in doc_ids:
            assert doc_id in ids, f"cluster {name}: {doc_id} not in corpus"


def test_broad_gold_shape() -> None:
    gold = load("gold_set_broad.yaml")
    assert len(gold["questions"]) == 8
    assert all(item.get("expected_clusters") for item in gold["questions"])
    for item in gold["questions"]:
        for cluster in item["expected_clusters"]:
            assert cluster in gold["clusters"]
    oracle = [item for item in gold["questions"] if item["id"] in {"B07", "B08"}]
    assert len(oracle) == 2
    assert all(item["category"] == "broad_oracle" for item in oracle)
    assert all(item.get("expected_answer") for item in oracle)
    assert all(len(item.get("must_cover", [])) >= 6 for item in oracle)


def test_broad_sources_and_clusters_exist() -> None:
    gold = load("gold_set_broad.yaml")
    ids = corpus_ids()
    for item in gold["questions"]:
        for source in item["expected_sources"]:
            doc_id, page = parse_source(source)
            assert doc_id in ids, f"{item['id']}: {doc_id} not in corpus"
            assert page is not None and 1 <= page <= 200
        for cluster in item["expected_clusters"]:
            assert cluster in gold["clusters"]
    for name, doc_ids in gold["clusters"].items():
        assert doc_ids, f"cluster {name} is empty"
        for doc_id in doc_ids:
            assert doc_id in ids, f"cluster {name}: {doc_id} not in corpus"


def test_broad_oracle_clusters() -> None:
    clusters = load("gold_set_broad.yaml")["clusters"]
    assert "2605.07161" in clusters["oracle_ground_truth"]
    assert "2506.23749" in clusters["oracle_repair"]
    assert "2506.18951" in clusters["oracle_db"]
