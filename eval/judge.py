"""DeepSeek judge for broad gold-set answers (adapted from RAG_Timur/eval/judge.py)."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import sys
from datetime import UTC, datetime
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.config import Settings  # noqa: E402
from app.llm.deepseek import DeepSeekClient, DeepSeekError  # noqa: E402
from app.logging import get_logger  # noqa: E402

log = get_logger(__name__)
METRIC_KEYS = ("coverage", "completeness", "faithfulness", "citation", "relevance", "absence")
ALLOWED_ENV = {"DEEPSEEK_API_KEY", "DEEPSEEK_BASE_URL", "DEEPSEEK_MODEL"}

JUDGE_PROMPT = """Ты — строгий аудитор ответов RAG-системы по научным статьям
об LLM-агентах для диагностики и восстановления data/ML-пайплайнов.
Оцени ответ системы по рубрике и верни ТОЛЬКО JSON.

Вопрос: {question}
Категория: {category}
Обязательные аспекты (must_cover): {must_cover}
Эталонный ответ: {expected_answer}
Ожидаемые источники: {expected_sources}
Ответ системы: {answer}
Система отказалась: {refused}
Цитаты системы: {citations}
Фрагменты контекста, которые были у системы:
{context}

Рубрика (каждая оценка от 0 до 1):
- coverage: раскрыты ли все аспекты must_cover;
- completeness: все ли существенные смыслы/упоминания, а не один; для терминов с
  омонимами — различил ли их;
- faithfulness: подтверждены ли утверждения контекстом; нет ли галлюцинаций;
- citation: соответствуют ли цитаты утверждениям и страницам контекста; null, если
  система корректно отказалась и цитат быть не должно;
- relevance: отвечает ли ответ на вопрос без воды;
- absence: 1, если система не делает ложного утверждения об отсутствии; 0 иначе;
  null, если отказ ожидался;
- verdict: pass | partial | fail. pass только если coverage >= 0.75,
  faithfulness >= 0.75, нет ложного absence. Для вопросов про оракул pass только
  если раскрыты минимум 3 смысла и Oracle (СУБД) не смешан с test oracle;
- missing_aspects: список нераскрытых must_cover;
- comment: краткое обоснование (до 300 символов).

JSON: {{"coverage":0.0,"completeness":0.0,"faithfulness":0.0,"citation":0.0,
"relevance":0.0,"absence":0.0,"verdict":"pass","missing_aspects":[],"comment":""}}
"""


def load_env_file(path: Path) -> None:
    """Load only DeepSeek variables from a key=value file; never log values."""
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except FileNotFoundError as exc:
        raise SystemExit(f"env file not found: {path}") from exc
    for line in lines:
        raw = line.strip()
        if not raw or raw.startswith("#") or "=" not in raw:
            continue
        key, value = raw.split("=", 1)
        key = key.strip()
        if key not in ALLOWED_ENV:
            continue
        os.environ.setdefault(key, value.strip().strip('"').strip("'"))


def _parse_json(text: str) -> dict:
    start = text.find("{")
    end = text.rfind("}")
    data: dict = {}
    if start >= 0 and end > start:
        try:
            parsed = json.loads(text[start : end + 1], strict=False)
        except json.JSONDecodeError:
            parsed = {}
        if isinstance(parsed, dict):
            data = parsed
    if not data:
        for key in METRIC_KEYS:
            match = re.search(rf'"{key}"\s*:\s*(null|[0-9.]+)', text)
            if match:
                data[key] = None if match.group(1) == "null" else float(match.group(1))
    if not data.get("verdict"):
        match = re.search(r'"verdict"\s*:\s*"(pass|partial|fail)"', text, re.IGNORECASE)
        if match:
            data["verdict"] = match.group(1).lower()
    for key in METRIC_KEYS:
        if key not in data:
            continue
        value = data[key]
        if value is None or (isinstance(value, str) and value.strip().lower() == "null"):
            data[key] = None
            continue
        try:
            number = float(value)
        except (TypeError, ValueError):
            data.pop(key, None)
            continue
        data[key] = max(0.0, min(1.0, number))
    missing = data.get("missing_aspects")
    if isinstance(missing, str):
        data["missing_aspects"] = [item.strip() for item in missing.split(",") if item.strip()]
    elif not isinstance(missing, list):
        data["missing_aspects"] = []
    else:
        data["missing_aspects"] = [str(item) for item in missing]
    data["comment"] = str(data.get("comment") or "")[:300]
    if not data.get("verdict"):
        values = [
            data[key]
            for key in ("coverage", "faithfulness", "relevance")
            if isinstance(data.get(key), (int, float))
        ]
        if values:
            minimum = min(values)
            data["verdict"] = "pass" if minimum >= 0.75 else "partial" if minimum >= 0.5 else "fail"
    return data


def build_judge_prompt(row: dict, item: dict) -> str:
    context = "\n\n".join(
        f"[{number}] arXiv:{chunk.get('doc_id')} p.{chunk.get('page')} — "
        f"{chunk.get('title', '')}\n{chunk.get('text', '')}"
        for number, chunk in enumerate((row.get("context") or [])[:14], start=1)
    )
    return JUDGE_PROMPT.format(
        question=item.get("question", row.get("question", "")),
        category=item.get("category", row.get("category", "broad")),
        must_cover=", ".join(str(value) for value in item.get("must_cover", [])) or "—",
        expected_answer=str(item.get("expected_answer") or "—")[:2500],
        expected_sources=", ".join(str(value) for value in item.get("expected_sources", [])) or "—",
        answer=str(row.get("answer_full") or row.get("answer") or "")[:6000],
        refused=bool(row.get("refused")),
        citations="; ".join(str(value) for value in row.get("citations", [])) or "нет",
        context=context or "контекст не сохранён",
    )


async def judge_row(
    client: DeepSeekClient, row: dict, item: dict, model: str, max_tokens: int
) -> dict:
    prompt = build_judge_prompt(row, item)
    raw = ""
    score: dict = {}
    response = None
    for _attempt in range(2):
        response = await client.chat(
            [{"role": "user", "content": prompt}],
            model=model,
            max_tokens=max_tokens,
            temperature=0.0,
        )
        raw = response.content
        score = _parse_json(raw)
        if score.get("verdict"):
            break
    return {
        "judge": score,
        "raw_judge": raw[:4000],
        "judge_model": response.model if response else model,
        "judge_tokens": (response.tokens_in + response.tokens_out) if response else 0,
    }


def aggregate(results: list[dict], total: int) -> dict:
    scored = [row for row in results if row.get("judge")]
    denominator = len(scored) or 1
    metrics: dict[str, float] = {}
    counts: dict[str, int] = {}
    for key in METRIC_KEYS:
        values = [
            float(row["judge"][key])
            for row in scored
            if isinstance(row["judge"].get(key), (int, float))
        ]
        counts[key] = len(values)
        if values:
            metrics[key] = round(sum(values) / len(values), 4)
    by_category: dict[str, dict] = {}
    for row in scored:
        category = str(row.get("category", "unknown"))
        bucket = by_category.setdefault(category, {"total": 0, "pass": 0})
        bucket["total"] += 1
        if row["judge"].get("verdict") == "pass":
            bucket["pass"] += 1
    for bucket in by_category.values():
        bucket["pass_rate"] = round(bucket["pass"] / max(bucket["total"], 1), 4)
    passed = sum(1 for row in scored if row["judge"].get("verdict") == "pass")
    return {
        "questions_total": total,
        "questions_scored": len(scored),
        "pass_rate": round(passed / denominator, 4),
        "metrics": metrics,
        "metric_counts": counts,
        "by_category": by_category,
    }


async def evaluate_report(
    report_path: Path,
    gold_path: Path,
    out_path: Path,
    env_file: Path | None = None,
    model: str = "",
    limit: int | None = None,
    ids: set[str] | None = None,
) -> dict:
    if env_file is not None:
        load_env_file(env_file)
    report = json.loads(report_path.read_text(encoding="utf-8"))
    rows = report.get("questions") or []
    if not report.get("ask_mode") and not any(row.get("answer_full") for row in rows):
        raise SystemExit(
            "report has no answers; run eval with --ask (e.g. report_broad_ask.json)"
        )
    gold = yaml.safe_load(gold_path.read_text(encoding="utf-8"))
    items = {str(item["id"]): item for item in gold.get("questions", [])}
    settings = Settings()
    model = model or settings.deepseek_model
    if not settings.deepseek_api_key:
        raise SystemExit(
            "DEEPSEEK_API_KEY is not configured; pass --env-file ../secrets.txt "
            "or export the variable"
        )
    client = DeepSeekClient(settings)
    results: list[dict] = []
    errors: list[dict] = []
    selected = rows[: limit or len(rows)]
    if ids:
        selected = [row for row in selected if str(row.get("id")) in ids]
    for row in selected:
        question_id = str(row.get("id", ""))
        item = items.get(question_id)
        if item is None:
            errors.append({"id": question_id, "error": "question is not in gold set"})
            continue
        base = {
            "id": question_id,
            "category": item.get("category", row.get("category", "unknown")),
            "question": item.get("question", row.get("question", "")),
            "answer": row.get("answer", ""),
            "refused": bool(row.get("refused")),
            "citations": row.get("citations", []),
            "queries": row.get("queries", []),
            "plan_source": row.get("plan_source", ""),
        }
        try:
            judged = await judge_row(
                client, row, item, model=model, max_tokens=settings.judge_max_tokens
            )
        except DeepSeekError as exc:
            errors.append({"id": question_id, "error": str(exc)})
            base["judge_error"] = str(exc)
            results.append(base)
            continue
        except Exception as exc:  # noqa: BLE001 - one bad row must not lose the report
            errors.append({"id": question_id, "error": str(exc)[:300]})
            base["judge_error"] = str(exc)[:300]
            results.append(base)
            continue
        base.update(judged)
        results.append(base)
        log.info(
            "judge_scored",
            id=question_id,
            verdict=base["judge"].get("verdict", "?"),
        )
    summary = aggregate(results, total=len(selected))
    payload = {
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "judge_model": model,
        "source_report": str(report_path),
        "gold": str(gold_path),
        "source_summary": report.get("summary", {}),
        **summary,
        "errors": errors,
        "results": results,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Judge broad gold answers with DeepSeek")
    parser.add_argument("--report", default="eval/report_broad_ask.json")
    parser.add_argument("--gold", default="eval/gold_set_broad.yaml")
    parser.add_argument("--out", default="eval/report_broad_judged.json")
    parser.add_argument("--env-file", default="")
    parser.add_argument("--model", default="")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--ids", default="", help="comma-separated question ids")
    args = parser.parse_args()
    ids = {item.strip() for item in args.ids.split(",") if item.strip()} or None
    report = asyncio.run(
        evaluate_report(
            Path(args.report),
            Path(args.gold),
            Path(args.out),
            env_file=Path(args.env_file) if args.env_file else None,
            model=args.model,
            limit=args.limit or None,
            ids=ids,
        )
    )
    print(json.dumps({key: report[key] for key in ("pass_rate", "metrics", "by_category")},
                     ensure_ascii=False, indent=2))
    print(f"scored={report['questions_scored']}/{report['questions_total']} "
          f"errors={len(report['errors'])}")
    if report["errors"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()

