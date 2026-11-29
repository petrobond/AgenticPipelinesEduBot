from __future__ import annotations

from pathlib import Path

import yaml

from eval.run_eval import parse_source

ROOT = Path(__file__).resolve().parents[1]


def load_gold() -> dict:
    return yaml.safe_load((ROOT / "eval" / "gold_set.yaml").read_text(encoding="utf-8"))


def corpus_ids() -> set[str]:
    lines = (ROOT / "corpus" / "ids.txt").read_text(encoding="utf-8").splitlines()
    return {line.strip() for line in lines if line.strip() and not line.startswith("#")}


def test_gold_set_shape() -> None:
    gold = load_gold()
    questions = gold["questions"]
    assert len(questions) == 29
    assert sum(1 for item in questions if item.get("expect_refusal")) == 5
    assert all(item.get("query") for item in questions)


def test_expected_sources_exist_in_corpus() -> None:
    ids = corpus_ids()
    assert len(ids) == 55
    for item in load_gold()["questions"]:
        for source in item.get("expected_sources", []):
            doc_id, _ = parse_source(source)
            assert doc_id in ids, f"{item['id']}: {doc_id} is not in corpus/ids.txt"
