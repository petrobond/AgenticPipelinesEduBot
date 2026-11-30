# Golden set по вопросам встречи (M01–M06)

Источник вопросов: `docs/meetings/2612-kotenev-sources.md`. Файл gold: `eval/gold_set_meetings.yaml`.
Корпус: 55 статей, 5028 чанков, `2026.11.29-r2`.

## Методика

- Retrieval: top-10 по полю `query`; отдельно planner off (baseline) и planner on (after).
- Ответы: 6 вопросов, считаются `answer_cluster_coverage`, `citation_validity`, `absence_false_positive`.
- Baseline = multi-query off + absence off; after = multi-query on + absence probe/gate.
- Отчёты: `eval/report_meetings_*` и `eval/report_main_*`.

## Сводка

| Метрика | baseline | after |
|---|---|---|
| recall@5 | 0.833 | 0.833 |
| recall@10 | 0.833 | 0.833 |
| MRR | 0.750 | 0.750 |
| cluster_coverage@5 | 0.861 | 0.861 |
| cluster_coverage@10 | 0.917 | 0.917 |
| diversity@10 | 0.550 | 0.550 |
| **answer_cluster_coverage** | **0.917** | **1.000** |
| citation_validity | 1.000 | 1.000 |
| absence_false_positive | 0.000 | 0.000 |

Основной gold (24 вопроса): recall@5 = 1.0, MRR = 0.979, refusal_accuracy = 1.0,
citation_validity = 0.972 (две статьи из трёх цитат — страница вне контекста удалена).

Регресс v0.3.0: meetings answer_cluster_coverage = 1.0, citation_validity = 0.9677
(M02/M03 — по одной удалённой странице), main gold citation_validity = 1.0,
refusal_accuracy = 1.0; отчёты `eval/report_meetings_ask_v030.json` и
`eval/report_main_ask_v030.json`.

## По вопросам (after)

| ID | answer coverage | Ключевые цитаты |
|---|---|---|
| M01 | 1.0 | 2607.02882 p.7; 2610.06971 p.10; 2604.27096 p.16 |
| M02 | 1.0 | 2610.06971 p.9; 2607.16161 p.4; 2609.33023 p.4 |
| M03 | 1.0 | 2507.21056 p.4; 2608.01955 p.13; 2512.23737 p.4; 2610.06971 p.17 |
| M04 | 1.0 | 2608.01955 p.9; 2610.06971 p.37; 2607.16161 p.5; 2512.23737 p.4 |
| M05 | 1.0 | 2608.01955 p.14; 2602.04261 p.4–5; 2510.09721 p.9 |
| M06 | 1.0 | 2512.23737 p.4; 2610.06971 p.7, p.21; 2604.27096 p.16 |

## Что изменилось

- **M02:** покрытие 0.5 → 1.0. Multi-query добавил 2607.16161 p.4 (fault injection planning)
  и 2609.33023 p.4 (SRE-Marathon) — в baseline их не было в контексте.
- Остальные вопросы были покрыты уже в baseline; planner не ухудшил top-5 благодаря
  защите первых 5 результатов основного запроса (без неё MRR broad падал 0.83 → 0.35).
- Out-of-corpus: 5/5 отказов после dense-гейта (cosine < 0.52); маркер `НЕТ_ОТВЕТА`
  теперь трактуется как чистый отказ.

## Ограничения

- `cluster_coverage@10` насыщена (0.92), поэтому не различает baseline и after;
  answer-level coverage и `must_cover` — более чувствительные метрики.
- Diversity не выросла (0.55): primary-prefix защищает топ, cap 3 на статью;
  для роста diversity нужно увеличивать контекст, а не top-10.
- Выборка 6 вопросов мала; выводы качественные, не статистические.
- Латентность по последним 80 ответам: p50 1.6 с, p95 4.0 с, max 5.2 с (≤ 8 с).
