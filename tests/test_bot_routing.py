from __future__ import annotations

from bot.commands import is_question_text


def test_plain_text_is_a_question() -> None:
    assert is_question_text("Как проверяют, что ремонт пайплайна сработал?")
    assert is_question_text("  blast radius и ложный ремонт  ")


def test_commands_are_not_questions() -> None:
    assert not is_question_text("/ask как проверить ремонт")
    assert not is_question_text("/stats")


def test_empty_text_is_not_a_question() -> None:
    assert not is_question_text("")
    assert not is_question_text("   ")
    assert not is_question_text(None)
