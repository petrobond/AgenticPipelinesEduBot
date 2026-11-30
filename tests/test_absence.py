from __future__ import annotations

from app.rag.absence import build_probe_query, claims_absence, sanitize_absence


def test_claims_absence_markers() -> None:
    assert claims_absence("В литературе это не обсуждается.")
    assert claims_absence("В предоставленных фрагментах нет информации о цене.")
    assert claims_absence("This is not discussed in the corpus.")


def test_contrast_is_not_absence() -> None:
    assert not claims_absence("Прямого определения нет, однако авторы описывают контур [x].")
    assert not claims_absence("Ремонт проверяют повторным запуском [arXiv:2608.01955 p.10].")


def test_probe_query_keeps_primary_and_ascii_terms() -> None:
    probe = build_probe_query("Где обсуждают blast radius и ETL?", "pipeline repair")
    assert probe.startswith("pipeline repair")
    assert "blast" in probe.lower() or "etl" in probe.lower()


def test_sanitize_absence_limits_scope() -> None:
    text = sanitize_absence("Тема не обсуждается в литературе.")
    assert "в найденных фрагментах не обсуждается" in text
    assert "в найденных фрагментах в найденных фрагментах" not in text
