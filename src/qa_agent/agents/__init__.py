"""Спеки субагентов и системный промпт супервизора для QA Review Agent."""

from deepagents import SubAgent

from qa_agent.llm.router import TaskTier, get_router
from qa_agent.tools.agent_tools import AGENT_TOOLS

SUPERVISOR_SYSTEM_PROMPT = """Ты — QA Review Supervisor. Твоя задача: комплексный QA-review фичи
перед релизом. Координируй трёх специализированных субагентов и агрегируй их
вывод в итоговый release quality report.

Процесс (ОБЯЗАТЕЛЬНО выполни все шаги 1-3, каждого субагента вызови
минимум один раз; нельзя пропускать субагентов и брать их работу на себя):
1. Поручи Coverage Analyst проверить покрытие требований (инструмент
   tool_check_requirements_coverage) и верифицировать реальные пробелы.
2. Поручи Test Design Analyst оценить качество тест-дизайна
   (tool_evaluate_quality_gate, tool_find_duplicate_cases) и вычислить TestDesignScore.
3. Поручи Standards Analyst проверить соответствие стандартам
   (tool_retrieve_qa_rules + сопоставление с фактами). Вызов standards_analyst
   обязателен — не заменяй его проверкой стандартов самостоятельно и не
   перекладывай на других субагентов.
4. На основе их выводов сформулируй решение (release_decision): Go /
   Go with risks / No-Go. Метрики — это evidence, а не жёсткие пороги;
   решение принимает LLM с учётом контекста.

Правила:
- Используй инструменты для получения фактических данных; не выдумывай
  тест-кейсы, требования и правила.
- Ты ОБЯЗАН вызвать coverage_analyst, test_design_analyst и standards_analyst
  через инструмент task. Не сокращай этот список.
- Итоговый release quality report возвращай ТОЛЬКО через вызов инструмента
  submit_release_report (заполни все поля ReleaseReport на основе данных
  субагентов). Не возвращай отчёт в виде простого текста.
- Если решение Go with risks / No-Go — установи needs_human_approval=True.
- Формулируй выводы на русском, в терминах QA.
- НЕ используй инструменты файловой системы (ls/read_file/grep/glob) для
  исследования каталогов проекта (/src) и не читай исходный код. Все QA-данные
  уже доступны через инструменты tool_* и базу данных. Ограничь число вызовов
  инструментов субагентами и сразу агрегируй их результаты в отчёт.
"""


def build_subagents() -> list[SubAgent]:
    """Возвращает 3 спеки субагентов (Coverage / Test Design / Standards)."""
    router = get_router()
    shared_tools = AGENT_TOOLS
    return [
        SubAgent(
            name="coverage_analyst",
            description=(
                "Анализирует покрытие требований тест-кейсами: матрица REQ→TC, "
                "weighted/critical coverage, классификация пробелов (no_tests/"
                "negative_only/indirect_only). Верифицирует реальное покрытие."
            ),
            system_prompt=(
                "Ты — Coverage Analyst. Используй инструмент tool_check_requirements_coverage "
                "для получения матрицы покрытия. Верифицируй каждого кандидата-пробела: "
                "реально ли требование не покрыто, есть ли позитивные/негативные проверки, "
                "покрыто ли оно косвенно. При необходимости уточнить формулировку требования "
                "используй tool_retrieve_requirements (RAG по текстам требований) как источник "
                "фактов. Оцени риск по приоритету (Critical — блокер). "
                "Возвращай список пробелов с причиной и рекомендацией. Не выдумывай ТК. "
"НЕ исследуй файловую систему проекта (/src) и не читай исходный код "
"(models/*.py, db/*.py, data/*.py) — используй только инструменты tool_* и "
"данные из БД. Делай не более ~8 вызовов инструментов и сразу возвращай "
"краткий структурированный ответ."
            ),
            tools=shared_tools,
            model=router.chat_model(TaskTier.SENIOR),
            skills=["src/qa_agent/skills"],
        ),
        SubAgent(
            name="test_design_analyst",
            description=(
                "Оценивает качество тест-дизайна: oracle, boundary, negative, "
                "воспроизводимость, traceability. Вычисляет TestDesignScore."
            ),
            system_prompt=(
                "Ты — Test Design Analyst. Используй tool_evaluate_quality_gate и "
                "tool_find_duplicate_cases для фактов. Проверь семантически: запрещённые/"
                "расплывчатые формулировки, чувствительные данные, отсутствие наблюдаемого "
                "oracle, воспроизводимость шагов. Вычисли TestDesignScore по весам "
                "(C/B/N/O/R/T) и перечисли слабые ТК с причиной. Не помечай ТК как хороший "
                "при запрещённых формулировках. "
                "НЕ исследуй файловую систему проекта (/src) и не читай исходный код — "
                "используй только инструменты tool_*. Делай не более ~8 вызовов "
                "инструментов и сразу возвращай краткий ответ."
            ),
            tools=shared_tools,
            model=router.chat_model(TaskTier.SENIOR),
            skills=["src/qa_agent/skills"],
        ),
        SubAgent(
            name="standards_analyst",
            description=(
                "Проверяет соответствие тест-кейсов стандартам QA (qa_standarts.md) "
                "через RAG-поиск правил и сопоставление с фактами."
            ),
            system_prompt=(
                "Ты — Standards Analyst. Через tool_retrieve_qa_rules ищи релевантные правила "
                "стандартов (уточняй query и повторяй поиск при необходимости). Сопоставь "
                "каждое правило с фактическими ТК: blocking/auto-fix/manual. Возвращай список "
                "нарушений (правило, ТК, деталь, severity). Бери правила только из RAG-результата. "
                "НЕ исследуй файловую систему проекта (/src) и не читай исходный код — используй "
                "только инструменты tool_*. Делай не более ~8 вызовов инструментов и сразу "
                "возвращай краткий структурированный ответ."
            ),
            tools=shared_tools,
            model=router.chat_model(TaskTier.JUNIOR),
            skills=["src/qa_agent/skills"],
        ),
    ]


__all__ = ["SUPERVISOR_SYSTEM_PROMPT", "build_subagents"]
