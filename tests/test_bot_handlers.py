from __future__ import annotations

from types import SimpleNamespace

from bot import commands


class FakeMessage:
    def __init__(self, text: str, user_id: int = 111) -> None:
        self.text = text
        self.from_user = SimpleNamespace(id=user_id)
        self.chat = SimpleNamespace(id=user_id)
        self.bot = SimpleNamespace(send_chat_action=self._action)
        self.answers: list[str] = []

    async def _action(self, *args, **kwargs) -> None:
        return None

    async def answer(self, text: str, **kwargs) -> None:
        self.answers.append(text)

    async def answer_document(self, *args, **kwargs) -> None:
        return None


class FakeClient:
    def __init__(self) -> None:
        self.questions: list[str] = []

    async def ask(self, question: str, user_id: int, top_k=None) -> dict:
        self.questions.append(question)
        return {
            "answer": "ответ с цитатой [arXiv:2608.01955 p.13]",
            "sources": [],
            "citations": [],
            "citation_validity": 1.0,
            "refused": False,
            "latency_ms": 5,
            "usage": {},
        }


def allow_all(monkeypatch) -> None:
    async def fake_guard(message, spend: bool = False) -> bool:
        return True

    monkeypatch.setattr(commands, "_guard", fake_guard)


def plain_answer(data: dict) -> str:
    return data["answer"]


async def test_plain_text_is_sent_as_a_question(monkeypatch) -> None:
    allow_all(monkeypatch)
    fake = FakeClient()
    monkeypatch.setattr(commands, "client", fake)
    monkeypatch.setattr(commands, "format_answer", plain_answer)
    message = FakeMessage("Как проверяют, что ремонт сработал?")
    await commands.on_text(message)
    assert fake.questions == ["Как проверяют, что ремонт сработал?"]
    assert message.answers and "arXiv:2608.01955" in message.answers[0]
    assert commands.LAST_ANSWERS[111]["question"] == "Как проверяют, что ремонт сработал?"


async def test_unknown_command_is_not_sent_as_a_question(monkeypatch) -> None:
    allow_all(monkeypatch)
    fake = FakeClient()
    monkeypatch.setattr(commands, "client", fake)
    message = FakeMessage("/unknown")
    await commands.on_text(message)
    assert fake.questions == []
    assert "Неизвестная команда" in message.answers[0]


async def test_too_long_question_is_rejected(monkeypatch) -> None:
    allow_all(monkeypatch)
    fake = FakeClient()
    monkeypatch.setattr(commands, "client", fake)
    message = FakeMessage("x" * (commands.MAX_QUESTION_CHARS + 1))
    await commands.on_text(message)
    assert fake.questions == []
    assert "Слишком длинный вопрос" in message.answers[0]
