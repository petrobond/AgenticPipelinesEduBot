# Оракул в корпусе: смыслы, gold B07/B08 и DeepSeek judge

## Зачем

Два вопроса — «Что за метод оракула?» и «В каком смысле в корпусе используется
термин оракул?» — проверяют не recall одного документа, а способность системы
различить несколько смыслов одного термина. До v0.3.0 первый вопрос не считался
широким и отвечал по одной статье (MLOps-Bench), второй переводился в мусорный
запрос `corpus linguistics term oracle meaning usage analysis` и получал отказ.

## Что есть в корпусе

`data/index/chunks.jsonl`, поиск по `oracle` (без учёта регистра): **95 чанков
в 13 статьях**. Основные смыслы:

| Смысл | Статьи (примеры страниц) | Что именно |
|---|---|---|
| expected solution / ground truth | 2501.06706 p.3, 2610.23506 p.5, 2605.17281 p.5 | эталонное решение задачи, с которым сравнивают агента |
| oracle patch / oracle surface | 2610.23506 p.3, p.5 | патч-эталон и поверхность изменений в MLOps-Bench |
| diagnosis/mitigation oracle | 2605.07161 p.3, p.6–7; 2610.00648 p.6; 2609.33023 p.4 | проверка диагноза и устранения сбоя в SREGym/Incident-Arena/SRE-Marathon |
| test oracle / oracle strength | 2506.23749 p.41; 2610.02363 p.4 | тесты как оракул; сила оракула как фактор несопоставимости repair-результатов |
| oracle как grader/verification | 2610.02363 p.4; 2607.02882 p.3 | verifying the oracle, replay-invariance oracle, workflow_oracle_verify_info |
| Oracle (СУБД) — омоним | 2506.18951 p.16; 2511.08042 p.3 | диалект SQL, не метод оракула |

## Runtime: `corpus/terms.yaml` + `TermCatalog`

`app/rag/terms.py` загружает курируемый YAML и определяет профиль термина:
alias (`оракул`, `oracle`, `test oracle`, ...) + sense-marker (`метод`, `термин`,
`смысл`, `подход`, `упомина`, `использ`, `значен`, `понима`, `означает`).
Для профиля planner не вызывает LLM и отдаёт три запроса:

1. `oracle expected solution test oracle verification oracle database sql dialect`
2. `test oracle oracle strength program repair evaluation`
3. `diagnosis mitigation oracle AIOpsLab expected solution workflow verification`

Профильные веса — `1.0,0.7,0.7`, `max_per_doc=2`: подзапросы получают больше
влияния, чем в общем broad-режиме, и в top-14 попадают APR survey, AIOpsLab,
FlowFixer, SREGym, ArrivalBench и Oracle DB. Общие broad-настройки не меняются.

`scripts/extract_terms.py` — offline-помощник для пополнения каталога: акронимы,
капитализированные фразы, n-граммы; `--focus oracle` фильтрует кандидатов.
Runtime его не использует.

## Gold

`eval/gold_set_broad.yaml`: B07/B08, кластеры `oracle_ground_truth`,
`oracle_repair`, `oracle_db`; `expected_answer` фиксирует все смыслы, включая
Oracle DB как омоним.

## DeepSeek judge

`eval/judge.py` читает отчёт `run_eval --ask` (с `answer_full` и `context`),
подставляет `must_cover`, `expected_answer`, цитаты и контекст в русскую рубрику
и просит JSON: `coverage`, `completeness`, `faithfulness`, `citation`,
`relevance`, `absence`, `verdict`, `missing_aspects`, `comment`. Судья запускается
локально, ключ берётся из `../secrets.txt` через `--env-file`; на VPS ключ не
попадает.

```bash
.venv/bin/python -m eval.judge \
  --report eval/report_broad_ask.json \
  --gold eval/gold_set_broad.yaml \
  --env-file ../secrets.txt \
  --out eval/report_broad_judged.json
```

## Результаты

Broad ask (8 вопросов, `--planner --ask`):

| Метрика | Значение |
|---|---|
| `cluster_coverage@5` | 0.8958 |
| `cluster_coverage@10` | 1.0000 |
| `diversity@10` | 0.5625 |
| `answer_cluster_coverage` | 1.0000 |
| `citation_validity` | 0.9750 |
| `absence_false_positive` | 0.0000 |

DeepSeek judge по B07/B08: `pass_rate=1.0`, `coverage=0.8875`,
`completeness=0.85`, `faithfulness=0.90`, `citation=0.85`, `relevance=0.95`,
`absence=1.0`. B08: coverage 0.875, faithfulness/citation 1.0; единственный
`missing_aspects` — «diagnosis oracle» описан через mitigation oracle.

Полный broad judge (8 вопросов): `pass_rate=0.50` (B05–B08 pass, B01–B04
partial/fail), `coverage=0.7256`, `faithfulness=0.725`. Это честный результат:
судья выявил, что старые широкие B01–B04 всё ещё не покрывают часть
`must_cover` и содержат слабо подтверждённые цитаты; B07/B08 — проходят.

B07/B08 идут через `plan_source="profile"`; в ответах B08 явно различены
expected solution/oracle patch, diagnosis/mitigation oracle, test oracle/oracle
strength, grader и Oracle СУБД. Полный отчёт — `eval/report_broad_judged.json`.
