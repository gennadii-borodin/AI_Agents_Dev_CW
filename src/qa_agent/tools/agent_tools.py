"""LLM-инструменты: обёртки детерминированных инструментов для агента.

Обёртки связывают engine/эмбеддинги из настроек, скрывая технические
параметры от модели, и возвращают JSON для удобного разбора агентом.
"""

from langchain_core.tools import tool
from pydantic import TypeAdapter

from qa_agent.config import get_settings
from qa_agent.evaluation.retry import ResilienceConfig, make_resilient
from qa_agent.models.results import DuplicateCandidate
from qa_agent.tools.check_requirements_coverage import check_requirements_coverage
from qa_agent.tools.evaluate_quality_gate import evaluate_quality_gate
from qa_agent.tools.find_duplicate_cases import find_duplicate_cases
from qa_agent.tools.retrieve_qa_rules import retrieve_qa_rules
from qa_agent.tools.retrieve_requirements import retrieve_requirements
from qa_agent.tracing.spans import span

# Устойчивость детерминированного слоя: retry + circuit breaker (M6).
_resilience = ResilienceConfig(
    max_attempts=max(1, get_settings().max_retries),
    backoff_base=0.5,
    failure_threshold=5,
    reset_timeout=30.0,
)
_resilient_coverage = make_resilient(check_requirements_coverage, _resilience)
_resilient_rules = make_resilient(retrieve_qa_rules, _resilience)
_resilient_reqs = make_resilient(retrieve_requirements, _resilience)
_resilient_dupes = make_resilient(find_duplicate_cases, _resilience)
_resilient_quality = make_resilient(evaluate_quality_gate, _resilience)


@tool
def tool_check_requirements_coverage() -> str:
    """Анализирует покрытие требований тест-кейсами.

    Возвращает JSON: матрицу REQ→TC, weighted/critical coverage и список
    кандидатов-пробелов (kind: no_tests/negative_only/indirect_only).
    Используй для верификации «реального» покрытия требований.
    """
    with span("tool.check_requirements_coverage", kind="TOOL"):
        return _resilient_coverage().model_dump_json()


@tool
def tool_retrieve_qa_rules(query: str, top_k: int = 5) -> str:
    """Ищет релевантные правила QA в стандартах (RAG, pgvector).

    Args:
        query: поисковый запрос на естественном языке (например,
            «формат id и обязательные метаданные тест-кейса»).
        top_k: число возвращаемых чанков стандарта.

    Возвращает JSON со списком найденных чанков (section, content, score).
    При необходимости уточни query и повтори поиск.
    """
    with span(
        "tool.retrieve_qa_rules",
        kind="TOOL",
        attributes={"tool.query": query, "tool.top_k": top_k},
    ):
        return _resilient_rules(query, top_k=top_k).model_dump_json()


@tool
def tool_find_duplicate_cases(threshold: float = 0.5) -> str:
    """Ищет кандидатов на дублирование тест-кейсов.

    Args:
        threshold: порог Жаккара для кандидата (0..1, по умолчанию 0.5).

    Возвращает JSON со списком пар (case_a, case_b, similarity, reason).
    Семантическое подтверждение дублей — за твоим суждением.
    """
    with span("tool.find_duplicate_cases", kind="TOOL", attributes={"tool.threshold": threshold}):
        payload = _resilient_dupes(threshold=threshold)
        return TypeAdapter(list[DuplicateCandidate]).dump_json(payload).decode("utf-8")


@tool
def tool_retrieve_requirements(query: str, top_k: int = 5) -> str:
    """Ищет релевантные требования в базе знаний (RAG, pgvector).

    Args:
        query: поисковый запрос на естественном языке (например,
            «требования про возврат платежа и отмену заказа»).
        top_k: число возвращаемых документов требований.

    Возвращает JSON со списком найденных требований
    (requirement_id, content, score). При необходимости уточни query
    и повтори поиск.
    """
    with span(
        "tool.retrieve_requirements",
        kind="TOOL",
        attributes={"tool.query": query, "tool.top_k": top_k},
    ):
        return _resilient_reqs(query, top_k=top_k).model_dump_json()


@tool
def tool_evaluate_quality_gate() -> str:
    """Проверяет quality-gate тест-кейсов (формальный чек-лист).

    Возвращает JSON: число прошедших/не прошедших и детали по каждому TC
    (валидность id, длина title, обязательные поля, шаги с expected_result,
    запрещённые формулировки). Семантику дооценивай сам.
    """
    with span("tool.evaluate_quality_gate", kind="TOOL"):
        return _resilient_quality().model_dump_json()


AGENT_TOOLS = [
    tool_check_requirements_coverage,
    tool_retrieve_qa_rules,
    tool_retrieve_requirements,
    tool_find_duplicate_cases,
    tool_evaluate_quality_gate,
]

__all__ = ["AGENT_TOOLS", "tool_check_requirements_coverage", "tool_retrieve_qa_rules",
           "tool_retrieve_requirements", "tool_find_duplicate_cases", "tool_evaluate_quality_gate"]
