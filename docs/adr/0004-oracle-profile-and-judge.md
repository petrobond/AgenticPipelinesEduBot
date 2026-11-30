# ADR 0004. Курируемый term catalog, профиль `oracle` и DeepSeek judge

Дата: 2026-11-30. Статус: принято.

## Контекст

Запросы про термин `оракул` показали два разных дефекта:

1. «Что за метод оракула?» короче 120 символов и не содержит broad-маркеров,
   поэтому planner не запускался; ответ строился по одной статье.
2. «В каком смысле в корпусе используется термин оракул?» переводился в
   `corpus linguistics term oracle meaning usage analysis`, dense-гейт не проходил,
   и система отказывалась отвечать.

При этом в корпусе 95 чанков в 13 статьях со словом `oracle` и несколько разных
смыслов: expected solution/oracle patch, diagnosis/mitigation oracle, test oracle/
oracle strength, oracle как grader, плюс омоним Oracle (СУБД).

## Решение

1. **Курируемый каталог терминов** `corpus/terms.yaml` вместо жёстко зашитых
   констант. Для термина задаются aliases, sense-markers, primary/hints и смыслы
   с queries/sources. `TermCatalog` загружает YAML один раз; при отсутствии/битом
   файле приложение работает по старым broad-маркерам.
2. **Детерминированный профиль в planner.** Если alias + sense-marker совпали,
   planner не вызывает LLM и возвращает три запроса с профильными весами
   `1.0,0.7,0.7` и `max_per_doc=2`. Это воспроизводимо и не меняет общие
   broad-настройки.
3. **Offline term extraction.** `scripts/extract_terms.py` извлекает кандидатов
   (акронимы, капитализированные фразы, n-граммы) и пишет
   `data/index/term_candidates.json`; runtime не извлекает термины из PDF.
4. **DeepSeek judge как eval-инструмент.** `eval/judge.py` оценивает ответы
   широкого gold set по рубрике (coverage, completeness, faithfulness, citation,
   relevance, absence, verdict). Судья запускается локально по сохранённому
   отчёту; ключ читается из `../secrets.txt` через `--env-file` и не попадает
   на VPS. Production продолжает работать на GigaChat.
5. **Граф терминов отложен.** RAG_Timur-граф — это граф ссылок ГОСТ→ГОСТ, а не
   term graph; для arXiv-корпуса нужен отдельный co-occurrence graph. Он
   включается только по измеренному триггеру (judge pass_rate < 0.75 или
   oracle coverage < 1.0) и только после A/B.

## Последствия

- Oracle-вопросы получают `plan_source="profile"` и 3 запроса; LLM-планировщик
  для них не вызывается, latency не растёт.
- Каталог можно расширять без изменения planner: новый термин — только YAML.
- Появляется eval-зависимость от DeepSeek API и `secrets.txt`; CI не требует
  ключа, тесты судьи используют mock transport.
- Курируемый каталог — это ручная работа; offline extractor снижает стоимость
  пополнения, но не заменяет ревью.
- Если каталог/граф не дают прироста, это фиксируется в отчёте, а не маскируется
  изменением gold под ответ.
