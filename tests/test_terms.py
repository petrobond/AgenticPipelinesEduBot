from __future__ import annotations

from pathlib import Path

import yaml

from app.rag.terms import TermCatalog, validate_catalog

ROOT = Path(__file__).resolve().parents[1]


def load_catalog() -> TermCatalog:
    return TermCatalog.load(ROOT / "corpus" / "terms.yaml")


def test_load_oracle_catalog() -> None:
    catalog = load_catalog()
    profile = catalog.get("oracle")
    assert profile is not None
    assert profile.name == "oracle"
    assert len(profile.senses) == 5
    assert {sense.id for sense in profile.senses} == {
        "expected_solution",
        "diagnosis_mitigation",
        "test_oracle",
        "verification",
        "oracle_db",
    }
    assert profile.primary.startswith("oracle expected solution")
    assert len(profile.hints) == 2


def test_detect_requires_alias_and_sense_marker() -> None:
    catalog = load_catalog()
    assert catalog.detect("что за метод оракула?") is not None
    assert catalog.detect("в каком смысле в корпусе используется термин оракул") is not None
    assert catalog.detect("Что такое Oracle Database?") is None
    assert catalog.detect("Кто автор OpenRCA?") is None


def test_detect_uses_longest_alias() -> None:
    catalog = load_catalog()
    profile = catalog.detect("в каком смысле используется test oracle")
    assert profile is not None
    assert profile.name == "oracle"


def test_missing_or_broken_catalog_is_empty(tmp_path: Path) -> None:
    missing = TermCatalog.load(tmp_path / "missing.yaml")
    assert len(missing) == 0
    assert missing.detect("что за метод оракула?") is None

    broken = tmp_path / "broken.yaml"
    broken.write_text("terms: [", encoding="utf-8")
    assert len(TermCatalog.load(broken)) == 0


def test_validate_sources() -> None:
    payload = yaml.safe_load((ROOT / "corpus" / "terms.yaml").read_text(encoding="utf-8"))
    assert validate_catalog(payload) == []
    payload["terms"][0]["senses"][0]["sources"] = ["not-a-source"]
    errors = validate_catalog(payload)
    assert any("sources" in error for error in errors)
