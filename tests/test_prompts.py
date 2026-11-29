from __future__ import annotations

from app.rag.prompts import NO_ANSWER_MARKER, looks_like_refusal


def test_explicit_marker() -> None:
    assert looks_like_refusal(NO_ANSWER_MARKER)
    assert looks_like_refusal(f"{NO_ANSWER_MARKER}. Уточните вопрос.")


def test_implicit_refusal() -> None:
    assert looks_like_refusal(
        "В предоставленных фрагментах нет информации о стоимости YandexGPT."
    )
    assert looks_like_refusal("Фрагменты не содержат ответа на этот вопрос.")


def test_nuanced_answer_is_not_refusal() -> None:
    assert not looks_like_refusal(
        "Прямого определения нет, однако авторы описывают контур восстановления "
        "[arXiv:2608.01955 p.10]."
    )
    assert not looks_like_refusal("Ремонт проверяют повторным запуском [arXiv:2608.01955 p.10].")
