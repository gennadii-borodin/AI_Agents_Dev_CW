"""Инструменты агентов (function calling).

Каждый инструмент — детерминированный слой (SQL/структура) + точка для
LLM-суждения (M5). Ошибки возвращаются через ``ToolError`` с кодом.
"""

from qa_agent.tools.check_requirements_coverage import check_requirements_coverage
from qa_agent.tools.errors import ToolError
from qa_agent.tools.evaluate_quality_gate import evaluate_quality_gate
from qa_agent.tools.find_duplicate_cases import find_duplicate_cases
from qa_agent.tools.retrieve_qa_rules import retrieve_qa_rules

__all__ = [
    "ToolError",
    "check_requirements_coverage",
    "evaluate_quality_gate",
    "find_duplicate_cases",
    "retrieve_qa_rules",
]
