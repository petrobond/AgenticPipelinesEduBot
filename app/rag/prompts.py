from __future__ import annotations

from app.models import Hit

NO_ANSWER_MARKER = "НЕТ_ОТВЕТА"

SYSTEM_PROMPT = (
    "Ты — научный ассистент по литературе об LLM-агентах для диагностики и восстановления "
    "конвейеров данных. Отвечай ТОЛЬКО по предоставленным фрагментам статей. "
    "Каждое содержательное утверждение сопровождай ссылкой строго в формате "
    "[arXiv:ID p.N], где ID и N берутся из заголовка фрагмента. "
    f"Если во фрагментах нет прямого ответа — ответь ровно одним словом {NO_ANSWER_MARKER} "
    "и не добавляй знания извне. Не подтверждай факты, которых нет в тексте, даже если они "
    "кажутся общеизвестными (цены, конфигурации, число параметров моделей). "
    "Не утверждай, что тема отсутствует в литературе: говори только о предоставленных "
    "фрагментах. Пиши по-русски, кратко и по делу, без вводных фраз. "
    "Если вопрос спрашивает о смыслах термина, подходах или упоминаниях, перечисли "
    "смыслы/категории явно и для каждого приведи источники; не смешивай омонимы "
    "(например, Oracle как СУБД и test oracle). Если фрагменты дают разные смыслы "
    "термина, раскрой каждый смысл и не своди ответ к одному; не ограничивайся "
    "первыми фрагментами."
)

TRANSLATE_PROMPT = (
    "You translate a research question into a SHORT English keyword query for full-text search.\n"
    "Rules:\n"
    "- output ONLY English words in Latin letters, 6-15 words;\n"
    "- keep technical terms (ETL, data pipeline, LLM agent, lineage, schema drift, rollback);\n"
    "- drop question words (what, which, how, why) and generic phrasing;\n"
    "- if the question asks about the meaning or usage of a term, output the term plus "
    "domain synonyms, not meta words like corpus, meaning, definition, linguistics;\n"
    "- do not answer the question, do not add quotes or explanations.\n"
    "Example: 'Какие работы проверяют, что ремонт сработал?' -> "
    "'verification repair effectiveness data pipeline benchmark'."
)

TRANSLATE_STRICT_REMINDER = (
    "REMINDER: the answer must contain only English words in Latin letters. "
    "Translate the question; do not answer it."
)

REFUSAL_TEXT = (
    "В найденных фрагментах корпуса нет ответа на этот вопрос. Переформулируйте запрос "
    "или спросите о теме, которая есть в 55 загруженных статьях (диагностика, "
    "восстановление, lineage, контракты данных, агентные архитектуры, бенчмарки)."
)

CONTRAST_MARKERS = ("однако", "но ", "при этом", "тем не менее", "с другой стороны")
REFUSAL_MARKERS = (
    "нет информации",
    "нет ответа",
    "не содержится",
    "не содержат",
    "не упоминается",
    "отсутствует информация",
    "no information",
)


def looks_like_refusal(answer: str) -> bool:
    """Detect an explicit or implicit refusal without discarding nuanced answers."""
    text = answer.strip()
    if NO_ANSWER_MARKER in text:
        return True
    head = text[:240].lower()
    if any(marker in head for marker in CONTRAST_MARKERS):
        return False
    return any(marker in head for marker in REFUSAL_MARKERS)


def build_context(hits: list[Hit], max_chars: int = 24000) -> str:
    parts: list[str] = []
    used = 0
    for number, hit in enumerate(hits, start=1):
        header = f"[{number}] arXiv:{hit.doc_id} p.{hit.page} — {hit.title}"
        if hit.section:
            header += f" (раздел: {hit.section})"
        block = f"{header}\n{hit.text}"
        if used + len(block) > max_chars:
            break
        parts.append(block)
        used += len(block)
    return "\n\n".join(parts)


def build_answer_messages(question: str, context: str, survey: bool = False) -> list[dict]:
    instruction = (
        "Ответь по-русски, каждое утверждение подкрепи ссылкой [arXiv:ID p.N]. "
        f"Если ответа нет — ответь ровно {NO_ANSWER_MARKER}."
    )
    if survey:
        instruction += (
            " Это широкий вопрос: перечисли все аспекты/смыслы, найденные во фрагментах, "
            "включая омонимы; не своди ответ к одному смыслу. Проверь также фрагменты "
            "в конце списка и для каждого смысла приведи цитату. Если термин — оракул, "
            "проверь отдельно: expected solution/oracle patch, diagnosis/mitigation oracle, "
            "test oracle/oracle strength, oracle как grader и Oracle (СУБД) как омоним."
        )
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {
            "role": "user",
            "content": (
                f"Вопрос: {question}\n\n"
                f"Фрагменты статей:\n{context}\n\n"
                f"{instruction}"
            ),
        },
    ]


def build_translate_messages(question: str, strict: bool = False) -> list[dict]:
    messages = [
        {"role": "system", "content": TRANSLATE_PROMPT},
        {"role": "user", "content": question},
    ]
    if strict:
        messages.append({"role": "user", "content": TRANSLATE_STRICT_REMINDER})
    return messages


PLAN_PROMPT = (
    "You split a broad research question into 2-3 SHORT English search queries that cover "
    "distinct aspects of the question.\n"
    "Rules:\n"
    "- every query uses only English words in Latin letters, 4-12 words;\n"
    "- keep technical terms (ETL, data pipeline, lineage, schema drift, repair, verification, "
    "autonomy, MTTR);\n"
    "- if the question is about a term with several meanings, cover each meaning;\n"
    "- do not answer the question and do not repeat the same aspect twice;\n"
    "- return ONLY a JSON array of strings, no explanations.\n"
    "Example: [\"pipeline repair verification sandbox replay\", "
    "\"repair success rate regression rate metrics\"]\n"
    "Example (term senses): [\"test oracle oracle strength program repair\", "
    "\"diagnosis mitigation oracle benchmark\", \"oracle expected solution verification\"]"
)


def build_plan_messages(question: str, max_queries: int) -> list[dict]:
    return [
        {"role": "system", "content": PLAN_PROMPT},
        {
            "role": "user",
            "content": (
                f"Question: {question}\n"
                f"Return at most {max_queries} English search queries as a JSON array."
            ),
        },
    ]
