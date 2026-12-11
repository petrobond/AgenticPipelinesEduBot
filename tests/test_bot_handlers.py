from __future__ import annotations

from types import SimpleNamespace

from aiogram.exceptions import TelegramNetworkError
from aiogram.methods import SendMessage

from bot import commands


class FakeMessage:
    def __init__(self, text: str, user_id: int = 111) -> None:
        self.text = text
        self.from_user = SimpleNamespace(id=user_id)
        self.chat = SimpleNamespace(id=user_id)
        self.bot = SimpleNamespace(send_chat_action=self._action)
        self.answers: list[str] = []
        self.documents: list[dict] = []

    async def _action(self, *args, **kwargs) -> None:
        return None

    async def answer(self, text: str, **kwargs) -> None:
        self.answers.append(text)

    async def answer_document(self, *args, **kwargs) -> None:
        self.documents.append({"args": args, "kwargs": kwargs})


class FakeClient:
    def __init__(self) -> None:
        self.questions: list[str] = []
        self.papers_calls: list[bool] = []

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

    async def papers(self, key_only: bool = False) -> dict:
        self.papers_calls.append(key_only)
        papers = [
            {
                "doc_id": "1702.00820",
                "title": "HoloClean",
                "chunks": 62,
                "pages": 11,
                "url": "https://example.com/1702.00820.pdf",
                "key": False,
                "role": "",
                "why": "",
            },
            {
                "doc_id": "2610.02363",
                "title": "ArrivalBench",
                "chunks": 96,
                "pages": 18,
                "url": "https://example.com/2610.02363.pdf",
                "key": True,
                "role": "core",
                "why": "replay oracle",
            },
        ]
        if key_only:
            papers = [paper for paper in papers if paper["key"]]
        return {"corpus_version": "test-r1", "total": len(papers), "papers": papers}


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


async def test_papers_command_sends_full_list(monkeypatch) -> None:
    allow_all(monkeypatch)
    fake = FakeClient()
    monkeypatch.setattr(commands, "client", fake)
    message = FakeMessage("/papers")
    await commands.cmd_papers(message, SimpleNamespace(args=""))
    assert fake.papers_calls == [False]
    assert message.answers
    assert "1702.00820" in message.answers[0]
    assert "★" in message.answers[0]
    assert "https://arxiv.org/pdf/1702.00820" in message.answers[0]
    assert "/papers key" in message.answers[-1]


async def test_papers_key_command_uses_key_only(monkeypatch) -> None:
    allow_all(monkeypatch)
    fake = FakeClient()
    monkeypatch.setattr(commands, "client", fake)
    message = FakeMessage("/papers key")
    await commands.cmd_papers(message, SimpleNamespace(args="key"))
    assert fake.papers_calls == [True]
    assert "2610.02363" in message.answers[0]
    assert "https://arxiv.org/pdf/2610.02363" in message.answers[0]
    assert "1702.00820" not in message.answers[0]


async def test_papers_full_sends_document(monkeypatch) -> None:
    allow_all(monkeypatch)
    fake = FakeClient()
    monkeypatch.setattr(commands, "client", fake)
    message = FakeMessage("/papers full")
    await commands.cmd_papers(message, SimpleNamespace(args="full"))
    assert fake.papers_calls == [False]
    assert len(message.documents) == 1
    uploaded = message.documents[0]["args"][0]
    assert uploaded.filename.startswith("litrag-sources-")
    assert message.documents[0]["kwargs"]["caption"].startswith("Полный список")


async def test_papers_api_error_is_reported(monkeypatch) -> None:
    allow_all(monkeypatch)

    class FailingClient(FakeClient):
        async def papers(self, key_only: bool = False) -> dict:
            raise commands.APIError(500, "boom")

    monkeypatch.setattr(commands, "client", FailingClient())
    message = FakeMessage("/papers")
    await commands.cmd_papers(message, SimpleNamespace(args=""))
    assert "Ошибка API (500)" in message.answers[0]


async def test_papers_key_empty_catalog(monkeypatch) -> None:
    allow_all(monkeypatch)

    class EmptyClient(FakeClient):
        async def papers(self, key_only: bool = False) -> dict:
            return {"corpus_version": "test-r1", "total": 0, "papers": []}

    monkeypatch.setattr(commands, "client", EmptyClient())
    message = FakeMessage("/papers key")
    await commands.cmd_papers(message, SimpleNamespace(args="key"))
    assert "Ключевые источники не настроены" in message.answers[0]


async def test_send_long_retries_network_error(monkeypatch) -> None:
    message = FakeMessage("x")
    calls = {"count": 0}

    async def flaky_answer(text: str, **kwargs) -> None:
        calls["count"] += 1
        if calls["count"] == 1:
            raise TelegramNetworkError(
                method=SendMessage(chat_id=1, text="x"),
                message="Connection reset by peer",
            )
        message.answers.append(text)

    async def no_sleep(*args, **kwargs) -> None:
        return None

    monkeypatch.setattr(commands.asyncio, "sleep", no_sleep)
    monkeypatch.setattr(message, "answer", flaky_answer)
    await commands._send_long(message, "hello")
    assert calls["count"] == 2
    assert message.answers == ["hello"]
