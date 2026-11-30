# Runbook

## 1. Локальный запуск

```bash
python3.12 -m venv .venv && .venv/bin/pip install -e ".[dev]"
cp deploy/.env.example deploy/.env      # вписать секреты, chmod 600
.venv/bin/python litrag_cli.py fetch    # 55 PDF + titles -> data/source, manifest.json
.venv/bin/python litrag_cli.py build    # chunks + BM25 + dense -> data/index
.venv/bin/python litrag_cli.py eval     # recall@5/10, MRR -> eval/report.json
.venv/bin/python litrag_cli.py eval --gold eval/gold_set_broad.yaml --planner \
  --report eval/report_broad.json          # покрытие кластеров на широких вопросах
.venv/bin/python litrag_cli.py eval --gold eval/gold_set_meetings.yaml --planner --ask \
  --report eval/report_meetings.json       # 6 вопросов встречи с руководителем
.venv/bin/python scripts/extract_terms.py --chunks data/index/chunks.jsonl \
  --out data/index/term_candidates.json --min-df 1 --focus oracle  # кандидаты для terms.yaml
.venv/bin/uvicorn app.main:app --port 8001
.venv/bin/python -m bot.main            # в отдельном терминале
```

Контрольные запросы:

```bash
curl -s localhost:8001/health | jq
.venv/bin/python litrag_cli.py search "verification of pipeline repair" --no-translate
.venv/bin/python litrag_cli.py ask "Как проверяют, что ремонт пайплайна сработал?" --json
```

### DeepSeek judge для широких ответов

`run_eval --ask` на VPS сохраняет `answer_full` и `context`; судья запускается локально,
ключ не попадает на сервер:

```bash
# 1) на VPS: broad ask
docker run --rm --user 0 --env-file deploy/.env \
  -v /opt/agentic-pipelines-edu:/src \
  -v /opt/agentic-pipelines-edu/data:/data \
  -w /src litrag:0.1.0 \
  python litrag_cli.py eval --gold eval/gold_set_broad.yaml --planner --ask \
  --report /data/index/reports/broad_ask.json

# 2) локально: скопировать отчёт и оценить
scp -o BindInterface=en0 \
  ultra:/opt/agentic-pipelines-edu/data/index/reports/broad_ask.json \
  eval/report_broad_ask.json
.venv/bin/python -m eval.judge \
  --report eval/report_broad_ask.json \
  --gold eval/gold_set_broad.yaml \
  --env-file ../secrets.txt \
  --out eval/report_broad_judged.json
```

`--env-file` читает только `DEEPSEEK_API_KEY`, `DEEPSEEK_BASE_URL`, `DEEPSEEK_MODEL`;
Telegram/GigaChat-ключи в процесс судьи не попадают. Без ключа судья завершается
с понятной ошибкой, не трогая отчёт.

## 2. Пересборка корпуса

```bash
.venv/bin/python litrag_cli.py fetch --force --only 2608.01955
.venv/bin/python litrag_cli.py build --no-dense     # быстрый BM25-only вариант
.venv/bin/python litrag_cli.py build                # полный, с эмбеддингами
```

`CORPUS_VERSION` берётся из env или генерируется как `YYYY.MM.DD-rN` и попадает в каждый чанк.

## 3. Деплой на VPS

Первый бутстрап (один раз):

```bash
ssh ultra
sudo mkdir -p /opt/agentic-pipelines-edu && sudo chown "$USER" /opt/agentic-pipelines-edu
git clone git@github.com:petrobond/AgenticPipelinesEduBot.git /opt/agentic-pipelines-edu
cd /opt/agentic-pipelines-edu
cp deploy/.env.example deploy/.env && chmod 600 deploy/.env   # вписать секреты и APP_IMAGE=ghcr.io/...
sudo chown -R 1000:1000 data
COMPOSE="sudo -n docker compose -p litrag --env-file deploy/.env -f deploy/docker-compose.yml"
$COMPOSE pull                      # образ уже собран релизом по тегу
$COMPOSE run --rm data python litrag_cli.py fetch --upload-s3
$COMPOSE run --rm data python litrag_cli.py build
$COMPOSE up -d
curl -fsS http://localhost:8001/health
```

Релиз: `git tag v0.1.0 && git push origin v0.1.0`. CI соберёт образ, задеплоит и проверит
`/health`; при провале `remote_deploy.sh` откатит `APP_IMAGE` на предыдущий.

## 4. Эксплуатация

- Логи: `docker logs litrag-app -f`, файл `data/index/litrag.log` (ротация 5 МБ × 2).
- Статистика: `/api/stats` или команда `/stats` в боте.
- Пересборка из бота: `/rebuild` (admin), затем проверить `/health` — версия корпуса изменится.
- Бэкап: `data/index` (индекс и usage) + `deploy/.env` (600). PDF можно восстановить командой `fetch`.

## 5. Типовые проблемы

| Симптом | Причина | Действие |
|---|---|---|
| `/health` 503, `index is not built` | не выполнен `build` | `compose run --rm data python litrag_cli.py build` |
| 401 на `/api/*` | не совпал `X-Internal-Token` | проверить `INTERNAL_API_TOKEN` в `.env` у app и bot |
| `/api/ask` 502 | GigaChat недоступен или лимит | проверить `/api/stats`, логи `llm_error`, повторить позже |
| Пустые `hits` | BM25-only и русский запрос | проверить `EMBEDDING_PROVIDER=cloudru` и `CLOUDRU_API_KEY` |
| Низкий `cluster_coverage` | planner не включён или запрос узкий | `--planner` в eval, проверить `MULTI_QUERY_ENABLED` и план запросов в отчёте |
| Oracle-вопрос отвечает одним смыслом или отказывает | каталог не загрузился | проверить `TERM_CATALOG_ENABLED`, `TERM_CATALOG_PATH`, `plan_source="profile"` в `/api/ask` |
| Ложное «не обсуждается» | слабый probe или порог | проверить `ABSENCE_PROBE_MIN_DENSE_SCORE` (0.52) и `absence_retried` в ответе |
| PDF-ссылка пустая | S3 не настроен | заполнить `S3_*` и пересобрать образ/перезапустить |
| PDF скачивается вместо открытия | S3 отдаёт `application/octet-stream` | presigned URL должен содержать `ResponseContentType=application/pdf` и `ResponseContentDisposition=inline` (см. `app/storage/s3.py`) |
| Бот молчит | не ваш ID в `TELEGRAM_USER_IDS` | проверить whitelist, перезапустить bot |
| `Conflict: terminated by other getUpdates` | тот же токен уже используется | остановить второй экземпляр бота (локальный или на сервере) |
| `CERTIFICATE_VERIFY_FAILED` | нет российского корневого CA | проверить `GIGACHAT_CA_BUNDLE=deploy/certs/russian_trusted_root_ca.crt` |

## 6. Безопасность

- `.env` только на сервере, права 600; в git — лишь `.env.example`.
- PDF и индексы в git не попадают (`.gitignore`, `.dockerignore`).
- Бот отвечает только ID из whitelist; API слушает 127.0.0.1 и требует внутренний токен.
- При подозрении на утечку: перевыпустить токен у @BotFather, обновить `.env`, `compose up -d bot`.
