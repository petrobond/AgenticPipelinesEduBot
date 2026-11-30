from __future__ import annotations

import html

LIMIT = 3900


def esc(value: str) -> str:
    return html.escape(value or "", quote=False)


def split_message(text: str, limit: int = LIMIT) -> list[str]:
    """Split long HTML text on newlines/spaces so Telegram accepts it."""
    if len(text) <= limit:
        return [text]
    parts: list[str] = []
    rest = text
    while len(rest) > limit:
        cut = rest.rfind("\n", 0, limit)
        if cut < limit // 2:
            cut = rest.rfind(" ", 0, limit)
        if cut < limit // 2:
            cut = limit
        parts.append(rest[:cut].rstrip())
        rest = rest[cut:].lstrip()
    if rest:
        parts.append(rest)
    return parts


def format_sources(sources: list[dict]) -> str:
    lines = ["<b>Источники</b>"]
    for number, source in enumerate(sources, start=1):
        label = esc(str(source.get("label", "")))
        url = str(source.get("url") or "")
        title = esc(str(source.get("title", "")))[:120]
        link = f'<a href="{esc(url)}">{label}</a>' if url else label
        lines.append(f"{number}. {link} — {title}")
    return "\n".join(lines)


def format_answer(data: dict) -> str:
    answer = esc(str(data.get("answer", ""))).strip()
    sources = data.get("sources") or []
    parts = [answer] if answer else []
    if sources:
        parts.append(format_sources(sources))
    footer: list[str] = []
    if data.get("citation_validity") is not None and not data.get("refused"):
        footer.append(f"цитаты: {int(float(data['citation_validity']) * 100)}% валидны")
    if data.get("absence_retried"):
        footer.append("проверка: повторный поиск")
    if data.get("latency_ms"):
        footer.append(f"{int(data['latency_ms'])} мс")
    if footer:
        parts.append(" · ".join(footer))
    return "\n\n".join(parts)


def format_hits(data: dict) -> str:
    hits = data.get("hits") or []
    if not hits:
        return "Ничего не найдено."
    queries = data.get("queries") or []
    suffix = f" (запросов: {len(queries)})" if len(queries) > 1 else ""
    lines = [f"<b>Поиск</b>: {esc(str(data.get('query_en', '')))}{suffix}"]
    for number, hit in enumerate(hits, start=1):
        title = esc(str(hit.get("title", "")))[:90]
        section = f" · {esc(str(hit['section']))}" if hit.get("section") else ""
        lines.append(
            f"\n<b>{number}. arXiv:{esc(str(hit['doc_id']))} p.{hit['page']}</b> "
            f"({float(hit.get('score', 0)):.4f}){section} — {title}\n"
            f"{esc(str(hit.get('snippet', '')))}"
        )
    return "\n".join(lines)
