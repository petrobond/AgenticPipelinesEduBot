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


def format_papers(data: dict, links: bool = False, arxiv_links: bool = False) -> str:
    papers = data.get("papers") or []
    version = esc(str(data.get("corpus_version", "")))
    total = data.get("total", len(papers))
    header = f"<b>Источники</b> ({total}" + (f", корпус {version}" if version else "") + ")"
    if not papers:
        return f"{header}\n\nНичего не найдено."
    lines = [header]
    for paper in papers:
        doc_id = esc(str(paper.get("doc_id", "")))
        label = f"arXiv:{doc_id}"
        url = (
            f"https://arxiv.org/pdf/{paper.get('doc_id', '')}"
            if arxiv_links
            else str(paper.get("url") or "")
        )
        if links and url:
            label = f'<a href="{esc(url)}">{label}</a>'
        star = "★ " if paper.get("key") else ""
        title = esc(str(paper.get("title", "")))[:140]
        suffix: list[str] = []
        pages = int(paper.get("pages") or 0)
        chunks = int(paper.get("chunks") or 0)
        if pages:
            suffix.append(f"{pages} с.")
        if chunks:
            suffix.append(f"{chunks} фр.")
        tail = f" ({', '.join(suffix)})" if suffix else ""
        lines.append(f"{star}{label} — {title}{tail}")
        if links and paper.get("why"):
            lines.append(f"  <i>{esc(str(paper['why']))}</i>")
    if not links:
        lines.append("")
        lines.append("PDF: /paper ID · ключевые: /papers key · полный список: /papers full")
    return "\n".join(lines)


def _markdown_paper(paper: dict) -> str:
    star = "★ " if paper.get("key") else ""
    doc_id = str(paper.get("doc_id", ""))
    url = str(paper.get("url") or "")
    label = f"[arXiv:{doc_id}]({url})" if url else f"arXiv:{doc_id}"
    line = f"- {star}{label} — {paper.get('title', '')}"
    why = str(paper.get("why") or "")
    if why:
        line += f"\n  - {why}"
    return line


def format_papers_markdown(data: dict) -> str:
    papers = data.get("papers") or []
    version = str(data.get("corpus_version", ""))
    lines = [f"# litrag: источники ({data.get('total', len(papers))})", ""]
    if version:
        lines += [f"Корпус: {version}", ""]
    key_papers = [paper for paper in papers if paper.get("key")]
    if key_papers:
        lines += ["## Ключевые", ""]
        lines += [_markdown_paper(paper) for paper in key_papers]
        lines.append("")
    lines += ["## Все статьи", ""]
    lines += [_markdown_paper(paper) for paper in papers]
    return "\n".join(lines).rstrip() + "\n"
