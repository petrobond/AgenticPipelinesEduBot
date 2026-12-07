# litrag — RAG по статьям об LLM-агентах для data pipelines

Telegram-бот и HTTP API, которые отвечают на вопросы по корпусу из **55 статей arXiv**
об агентах для диагностики и восстановления конвейеров данных. Ответ строится только
по найденным фрагментам, каждое утверждение сопровождается цитатой `[arXiv:ID p.N]`,
а PDF открывается на нужной странице.

Проект — инструментальная часть ВКР НИУ ВШЭ (тема: LLM-based agents for automated
diagnosis and recovery of data pipelines). Публикуется только этот каталог.

## Что умеет

- гибридный поиск: BM25 + dense-эмбеддинги (Cloud.ru BGE-M3) + reciprocal rank fusion;
- multi-query для широких вопросов: 2–3 подзапроса, взвешенный RRF, кэш планов;
- диверсификация выдачи: не более 3 чанков с одной статьи, контекст 14 чанков;
- проверка утверждений об отсутствии целевым probe-поиском (порог dense-cosine 0.52);
- курируемый каталог терминов (`corpus/terms.yaml`) для многозначных терминов: профиль `oracle`, 3 запроса, `plan_source="profile"`;
- DeepSeek-судья широких ответов (`eval/judge.py`) с проверкой coverage/completeness/faithfulness;
- перевод запроса RU→EN с кэшем (GigaChat), ответ по-русски по англоязычным статьям;
- строгая проверка цитат: несуществующие пары `(ID, страница)` вырезаются из ответа;
- отказ, если в корпусе нет ответа (порог RRF и пустая выдача);
- PDF по запросу: presigned S3 URL открывается в браузере (inline) сразу на странице `#page=N`;
- каталог всех источников: `/papers` (55 статей с короткими arXiv-ссылками), `/papers key` (5 ключевых с обоснованием), `/papers full` (markdown с PDF-ссылками); ключевые — `corpus/key_papers.yaml`;
- whitelist в Telegram, лимиты запросов, внутренний токен между ботом и API;
- индекс пересобирается одной командой; версия корпуса фиксируется в `meta.json`.

## Корпус

`corpus/ids.txt` — 55 arXiv ID. PDF скачиваются командой `fetch` в `data/source`
и никогда не коммитятся. Темы: self-healing пайплайны, RCA/AIOps, ремонт ETL/SQL,
контракты данных, бенчмарки агентов, провенанс, основополагающие работы.

## Архитектура

```
Telegram (whitelist) ── bot (aiogram 3) ──HTTP── app (FastAPI, 127.0.0.1:8001)
                                                │
        вопрос ── term catalog/profile (oracle) ─┤
                 перевод RU→EN (GigaChat, кэш) ─┤
                                                ├─ BM25 top-40 ─┐
                                                ├─ dense top-40 ─┴─ RRF(k=60) → top-8
                                                ├─ GigaChat Ultra→Pro→Lite
                                                └─ проверка цитат → ответ + источники

data/source/*.pdf     data/index/{chunks.jsonl,bm25.json,dense.npz,meta.json}
```

## Быстрый старт

```bash
python3.12 -m venv .venv && .venv/bin/pip install -e ".[dev]"
cp deploy/.env.example deploy/.env && chmod 600 deploy/.env   # вписать секреты
.venv/bin/python litrag_cli.py fetch          # 55 PDF + titles + manifest
.venv/bin/python litrag_cli.py build          # chunks + BM25 + dense
.venv/bin/python litrag_cli.py eval           # recall@5/10, MRR
.venv/bin/uvicorn app.main:app --port 8001
.venv/bin/python -m bot.main                  # отдельный терминал
```

Минимально нужны `TELEGRAM_BOT_TOKEN`, `TELEGRAM_USER_IDS`, `GIGACHAT_CREDENTIALS`.
Без `CLOUDRU_API_KEY` работает BM25-only режим (`EMBEDDING_PROVIDER=none`).

## CLI

| Команда | Назначение |
|---|---|
| `fetch [--force] [--only ID] [--upload-s3]` | скачать PDF, титулы, манифест sha256 |
| `build [--no-dense] [--version V]` | собрать чанки, BM25 и dense-индекс |
| `search "query" [--no-translate] [--json]` | только поиск |
| `ask "вопрос" [--json]` | полный ответ с цитатами |
| `paper ID [--page N]` | presigned ссылка на PDF |
| `papers [--key-only] [--json]` | каталог 55 статей: ID, название, страницы, чанки, PDF |
| `stats` | размер индекса и статистика запросов |
| `eval [--ask] [--planner] [--report PATH]` | gold set: recall@5/10, MRR, citation validity, coverage |
| `python -m eval.judge --report ...` | DeepSeek-судья широких ответов (coverage/completeness/faithfulness) |
| `check-citations FILE` | проверить все цитаты в markdown по индексу |

## API

`GET /health`, `POST /api/search`, `POST /api/ask`, `GET /api/paper/{id}`, `GET /api/papers`, `GET /api/stats`.
Все `/api/*` требуют заголовок `X-Internal-Token` (если задан `INTERNAL_API_TOKEN`).
`GET /api/papers?key_only=true` возвращает только ключевые статьи.
Схемы — в `/docs` (OpenAPI).

## Telegram-бот

Любой текст без команды обрабатывается как `/ask` — достаточно написать вопрос.
Команды: `/ask`, `/search`, `/papers`, `/paper`, `/sources`, `/export`, `/stats`, `/help`;
`/papers key` — ключевые статьи, `/papers full` — файл со всеми PDF-ссылками;
администратору — `/rebuild` и `/logs`. Бот отвечает только ID из `TELEGRAM_USER_IDS`.

## Качество поиска

<!-- EVAL:START -->
Gold set: 24 вопроса по 7 категориям + 5 вопросов вне корпуса (`eval/gold_set.yaml`).

| Режим | recall@5 | recall@10 | MRR |
|---|---|---|---|
| EN-запросы (gold `query`) | 1.00 | 1.00 | 0.979 |
| RU→EN перевод (как в боте) | 1.00 | 1.00 | 0.859 |

Ответы (`litrag_cli.py eval --ask`, 24 вопроса): **citation_validity = 0.97**,
**refusal_accuracy = 1.00** (5/5 вопросов вне корпуса), answered = 24/24.
Отчёты: `eval/report.json`, `eval/report_translate.json`,
`eval/report_broad_ask.json`, `eval/report_broad_judged.json`
(B07/B08 — `eval/report_broad_judged_oracle.json`).

Широкие вопросы: `eval/gold_set_broad.yaml` (8, включая B07/B08 про оракул), вопросы встречи с руководителем: `eval/gold_set_meetings.yaml` (6). Метрики: `cluster_coverage@5/10`, `diversity@10`, `answer_cluster_coverage`, `absence_false_positive`. Ответы широкого набора проверяются судьёй DeepSeek (`eval/judge.py`).

<!-- BROAD:START -->
| Набор | cluster_coverage@5 | cluster_coverage@10 | diversity@10 |
|---|---|---|---|
| `gold_set_broad.yaml` (8) | 0.90 | 1.00 | 0.56 |
| `gold_set_meetings.yaml` (6) | 0.86 | 0.92 | 0.55 |

Ответы на широком наборе (8): `answer_cluster_coverage` = **1.00**,
`citation_validity` = 0.975, `absence_false_positive` = 0.00.
B07/B08 («Что за метод оракула?», «В каком смысле используется термин оракул?»)
идут через `plan_source="profile"` и покрывают expected solution, diagnosis/mitigation
oracle, test oracle/oracle strength, oracle как grader и Oracle (СУБД) как омоним.
DeepSeek judge: **pass_rate 0.50 (4/8)**; B05–B08 pass, B01–B04 partial/fail
(не хватает dynamic verification/sandbox replay, risk tiers/escalation, provenance graph;
часть цитат не подтверждена). Полные оценки — `eval/report_broad_judged.json`,
B07/B08 — `eval/report_broad_judged_oracle.json` (обе pass).

Ответы на вопросах встречи (6): `answer_cluster_coverage` = **1.00** (baseline 0.92),
`citation_validity` = 1.00, `absence_false_positive` = 0.00.
Латентность: p50 1.6 с, p95 4.0 с (последние 80 ответов).
<!-- BROAD:END -->
<!-- EVAL:END -->

## Деплой

Docker Compose (`deploy/`), CI (ruff + pytest + gitleaks + сборка linux/amd64) и релиз
по тегу: GHCR → SSH → `/opt/agentic-pipelines-edu` → healthcheck → откат при ошибке.
Подробности и типовые проблемы — `docs/runbook.md`, решения — `docs/adr/`.

## Безопасность

Секреты только в `deploy/.env` (600), PDF и индексы — в `.gitignore`/`.dockerignore`,
`gitleaks` в CI, whitelist в боте, API на localhost. См. `docs/runbook.md`.

## Лицензия

MIT. Адаптированные модули gostrag перечислены в `NOTICE`.
