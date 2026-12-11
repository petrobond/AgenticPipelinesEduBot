from __future__ import annotations

import asyncio
import contextlib
import re
import sys
from datetime import UTC, datetime
from pathlib import Path

import httpx
from aiogram import F, Router
from aiogram.exceptions import TelegramNetworkError, TelegramRetryAfter
from aiogram.filters import Command, CommandObject, CommandStart
from aiogram.types import BufferedInputFile, Message

from app.config import get_settings
from app.guard.rate_limit import SlidingWindowLimiter
from bot.client import APIClient, APIError
from bot.formatting import (
    esc,
    format_answer,
    format_hits,
    format_papers,
    format_papers_markdown,
    split_message,
)

settings = get_settings()
router = Router()
client = APIClient(settings.ask_api_url, settings.internal_api_token, settings.bot_request_timeout_sec)
hour_limiter = SlidingWindowLimiter(settings.hourly_questions_per_user, 3600)
day_limiter = SlidingWindowLimiter(settings.daily_questions_per_user, 86400)
LAST_ANSWERS: dict[int, dict] = {}
REBUILD_LOCK = asyncio.Lock()
DOC_ID_RE = re.compile(r"^\d{4}\.\d{4,5}$")
MAX_QUESTION_CHARS = 2000

HELP_TEXT = (
    "<b>litrag</b> — ответы по 55 статьям arXiv о LLM-агентах для диагностики "
    "и восстановления конвейеров данных.\n\n"
    "<b>Вопросы</b>\n"
    "Просто напишите вопрос текстом — отвечу так же, как по команде /ask.\n"
    "/ask вопрос — ответ строго по статьям, с цитатами [arXiv:ID p.N]\n"
    "/search запрос — только поиск фрагментов\n\n"
    "<b>Источники</b>\n"
    "/papers — список всех статей корпуса\n"
    "/papers key — ключевые статьи с обоснованием\n"
    "/papers full — полный список с PDF-ссылками (файл)\n"
    "/paper ID [страница] — ссылка на PDF (откроется на нужной странице)\n"
    "/sources — источники последнего ответа\n"
    "/export — markdown с вопросом, ответом и ссылками\n\n"
    "<b>Служебное</b>\n"
    "/stats — статистика индекса и запросов\n"
    "Администратору: /rebuild, /logs\n\n"
    "Пример: <i>какие работы проверяют, что ремонт пайплайна действительно сработал?</i>"
)


async def _guard(message: Message, spend: bool = False) -> bool:
    user = message.from_user
    if user is None or user.id not in settings.allowed_user_ids:
        await message.answer("Доступ закрыт. Бот работает только для авторизованных пользователей.")
        return False
    if spend and not hour_limiter.allow(user.id):
        await message.answer(
            f"Лимит {settings.hourly_questions_per_user} запросов в час исчерпан. "
            f"Повторите через {hour_limiter.retry_after(user.id)} с."
        )
        return False
    if spend and not day_limiter.allow(user.id):
        await message.answer(f"Дневной лимит {settings.daily_questions_per_user} запросов исчерпан.")
        return False
    return True


async def _typing(message: Message) -> None:
    with contextlib.suppress(Exception):
        await message.bot.send_chat_action(message.chat.id, "typing")


async def _answer_with_retry(message: Message, text: str, **kwargs) -> None:
    """Retry transient Telegram network errors instead of losing the reply."""
    attempts = 3
    for attempt in range(attempts):
        try:
            await message.answer(text, **kwargs)
            return
        except TelegramRetryAfter as exc:
            if attempt == attempts - 1:
                raise
            await asyncio.sleep(min(float(exc.retry_after), 10.0))
        except TelegramNetworkError:
            if attempt == attempts - 1:
                raise
            await asyncio.sleep(1.5 * (attempt + 1))


async def _send_long(message: Message, text: str) -> None:
    for part in split_message(text):
        await _answer_with_retry(message, part)


@router.message(CommandStart())
async def cmd_start(message: Message) -> None:
    if not await _guard(message):
        return
    await message.answer(HELP_TEXT)


@router.message(Command("help"))
async def cmd_help(message: Message) -> None:
    if not await _guard(message):
        return
    await message.answer(HELP_TEXT)


def is_question_text(text: str | None) -> bool:
    """Plain text is a question; slash commands are handled by their own routers."""
    value = (text or "").strip()
    return bool(value) and not value.startswith("/")


async def run_ask(message: Message, question: str) -> None:
    question = question.strip()
    if not question:
        await message.answer("Напишите вопрос текстом или после /ask.")
        return
    if len(question) > MAX_QUESTION_CHARS:
        await message.answer(
            f"Слишком длинный вопрос: максимум {MAX_QUESTION_CHARS} символов."
        )
        return
    if not await _guard(message, spend=True):
        return
    await _typing(message)
    try:
        data = await client.ask(question, message.from_user.id)
    except APIError as exc:
        await message.answer(f"Ошибка API ({exc.status}): {esc(exc.detail[:200])}")
        return
    except httpx.HTTPError:
        await message.answer("API недоступен. Проверьте, что контейнер app запущен.")
        return
    LAST_ANSWERS[message.from_user.id] = {"question": question, **data}
    await _send_long(message, format_answer(data))


@router.message(Command("ask"))
async def cmd_ask(message: Message, command: CommandObject) -> None:
    await run_ask(message, command.args or "")


@router.message(Command("search"))
async def cmd_search(message: Message, command: CommandObject) -> None:
    if not await _guard(message, spend=True):
        return
    query = (command.args or "").strip()
    if not query:
        await message.answer("Использование: <code>/search запрос</code>")
        return
    await _typing(message)
    try:
        data = await client.search(query, message.from_user.id, top_k=8)
    except APIError as exc:
        await message.answer(f"Ошибка API ({exc.status}): {esc(exc.detail[:200])}")
        return
    except httpx.HTTPError:
        await message.answer("API недоступен.")
        return
    await _send_long(message, format_hits(data))


@router.message(Command("paper"))
async def cmd_paper(message: Message, command: CommandObject) -> None:
    if not await _guard(message):
        return
    parts = (command.args or "").split()
    if not parts or not DOC_ID_RE.match(parts[0]):
        await message.answer("Использование: <code>/paper 2608.01955 [страница]</code>")
        return
    page = int(parts[1]) if len(parts) > 1 and parts[1].isdigit() else 0
    try:
        data = await client.paper(parts[0], page)
    except (APIError, httpx.HTTPError) as exc:
        await message.answer(f"Не удалось получить ссылку: {esc(str(exc)[:200])}")
        return
    if not data.get("url"):
        await message.answer("S3 не настроен, ссылка на PDF недоступна.")
        return
    title = esc(str(data.get("title", "")))
    url = esc(str(data["url"]))
    await _answer_with_retry(
        message, f'<b>arXiv:{esc(parts[0])}</b> {title}\n<a href="{url}">Открыть PDF</a>'
    )


@router.message(Command("papers"))
async def cmd_papers(message: Message, command: CommandObject) -> None:
    if not await _guard(message):
        return
    mode = (command.args or "").strip().lower()
    key_only = mode == "key"
    try:
        data = await client.papers(key_only=key_only)
    except APIError as exc:
        await message.answer(f"Ошибка API ({exc.status}): {esc(exc.detail[:200])}")
        return
    except httpx.HTTPError:
        await message.answer("API недоступен. Проверьте, что контейнер app запущен.")
        return
    if mode == "full":
        stamp = datetime.now(UTC).strftime("%Y%m%d-%H%M%S")
        content = format_papers_markdown(data).encode("utf-8")
        await message.answer_document(
            BufferedInputFile(content, filename=f"litrag-sources-{stamp}.md"),
            caption=f"Полный список источников ({data.get('total', 0)})",
        )
        return
    if key_only and not data.get("papers"):
        await message.answer("Ключевые источники не настроены (corpus/key_papers.yaml).")
        return
    if not data.get("papers"):
        await message.answer("Источники не найдены.")
        return
    text = format_papers(data, links=True, arxiv_links=True)
    if not key_only:
        text += "\n\nPDF: /paper ID · ключевые: /papers key · полный список: /papers full"
    await _send_long(message, text)


@router.message(Command("sources"))
async def cmd_sources(message: Message) -> None:
    if not await _guard(message):
        return
    data = LAST_ANSWERS.get(message.from_user.id)
    if not data:
        await message.answer("Сначала задайте вопрос через /ask.")
        return
    sources = data.get("sources") or []
    if not sources:
        await message.answer("В последнем ответе нет источников.")
        return
    await _send_long(message, format_answer({"answer": "", "sources": sources}))


@router.message(Command("export"))
async def cmd_export(message: Message) -> None:
    if not await _guard(message):
        return
    data = LAST_ANSWERS.get(message.from_user.id)
    if not data:
        await message.answer("Сначала задайте вопрос через /ask.")
        return
    stamp = datetime.now(UTC).strftime("%Y%m%d-%H%M%S")
    lines = [
        "# litrag export",
        "",
        f"**Вопрос:** {data['question']}",
        "",
        "## Ответ",
        "",
        data.get("answer", ""),
        "",
        "## Источники",
        "",
    ]
    for number, source in enumerate(data.get("sources") or [], start=1):
        url = source.get("url") or ""
        label = source.get("label", "")
        title = source.get("title", "")
        link = f"[{label}]({url})" if url else label
        lines.append(f"{number}. {link} — {title}")
    content = "\n".join(lines).encode("utf-8")
    await message.answer_document(
        BufferedInputFile(content, filename=f"litrag-{stamp}.md"),
        caption="Экспорт ответа и источников",
    )


@router.message(Command("stats"))
async def cmd_stats(message: Message) -> None:
    if not await _guard(message):
        return
    try:
        data = await client.stats()
    except (APIError, httpx.HTTPError) as exc:
        await message.answer(f"Статистика недоступна: {esc(str(exc)[:200])}")
        return
    usage = data.get("usage", {})
    text = (
        f"<b>Индекс</b>: {esc(str(data.get('corpus_version', '')))}\n"
        f"статей: {data.get('docs', 0)}, чанков: {data.get('chunks', 0)}, "
        f"векторов: {data.get('dense_vectors', 0)}\n\n"
        f"<b>Запросы за {usage.get('days', 0)} дн.</b>\n"
        f"вопросов: {usage.get('asks', 0)}, отказов: {usage.get('refusals', 0)}\n"
        f"латентность p50/p95: {usage.get('latency_p50_ms', 0)}/{usage.get('latency_p95_ms', 0)} мс\n"
        f"токены: {usage.get('tokens_in', 0)}/{usage.get('tokens_out', 0)}"
    )
    await _answer_with_retry(message, text)


@router.message(Command("rebuild"))
async def cmd_rebuild(message: Message) -> None:
    if not await _guard(message):
        return
    if message.from_user.id not in settings.admin_user_ids:
        await message.answer("Команда доступна только администратору.")
        return
    if REBUILD_LOCK.locked():
        await message.answer("Пересборка уже идёт.")
        return
    async with REBUILD_LOCK:
        await message.answer("Пересобираю индекс из data/source. Это может занять несколько минут.")
        root = Path(__file__).resolve().parents[1]
        proc = await asyncio.create_subprocess_exec(
            sys.executable,
            "litrag_cli.py",
            "build",
            cwd=str(root),
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.STDOUT,
        )
        try:
            out, _ = await asyncio.wait_for(proc.communicate(), timeout=1800)
        except TimeoutError:
            proc.kill()
            await message.answer("Таймаут сборки (30 мин).")
            return
        tail = out.decode("utf-8", "replace")[-1500:]
        await message.answer(f"<pre>{esc(tail)}</pre>")


@router.message(Command("logs"))
async def cmd_logs(message: Message) -> None:
    if not await _guard(message):
        return
    if message.from_user.id not in settings.admin_user_ids:
        await message.answer("Команда доступна только администратору.")
        return
    path = Path(settings.log_file) if settings.log_file else None
    if path is None or not path.exists():
        await message.answer("Файл логов не настроен (LOG_FILE).")
        return
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()[-50:]
    await message.answer(f"<pre>{esc(chr(10).join(lines))[-3500:]}</pre>")


@router.message(F.text)
async def on_text(message: Message) -> None:
    text = (message.text or "").strip()
    if is_question_text(text):
        await run_ask(message, text)
        return
    if not await _guard(message):
        return
    await message.answer("Неизвестная команда. /help — список команд.")


@router.message()
async def on_unsupported(message: Message) -> None:
    if not await _guard(message):
        return
    await message.answer("Пришлите вопрос текстом — отвечу так же, как по команде /ask.")
