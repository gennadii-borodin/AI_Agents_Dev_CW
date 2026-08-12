"""Тесты LLM-обёрток инструментов (M5).

Проверяем структуру AGENT_TOOLS и имена инструментов без реальных вызовов
детерминированного слоя и LLM.
"""

from langchain_core.tools import BaseTool

from qa_agent.tools.agent_tools import (
    AGENT_TOOLS,
    tool_check_requirements_coverage,
    tool_evaluate_quality_gate,
    tool_find_duplicate_cases,
    tool_retrieve_qa_rules,
    tool_retrieve_requirements,
)

EXPECTED_TOOLS = {
    "tool_check_requirements_coverage",
    "tool_retrieve_qa_rules",
    "tool_retrieve_requirements",
    "tool_find_duplicate_cases",
    "tool_evaluate_quality_gate",
}


def test_agent_tools_count() -> None:
    """AGENT_TOOLS содержит ровно 5 инструментов."""
    assert len(AGENT_TOOLS) == 5


def test_agent_tools_are_tool_objects() -> None:
    """Каждый элемент AGENT_TOOLS — langchain-инструмент с ожидаемым именем."""
    names = {t.name for t in AGENT_TOOLS}
    assert names == EXPECTED_TOOLS
    for tool_obj in AGENT_TOOLS:
        assert isinstance(tool_obj, BaseTool)
        assert tool_obj.description


def test_agent_tools_have_docstrings() -> None:
    """У каждой обёртки задано описание для агента."""
    for tool_obj in (
        tool_check_requirements_coverage,
        tool_retrieve_qa_rules,
        tool_retrieve_requirements,
        tool_find_duplicate_cases,
        tool_evaluate_quality_gate,
    ):
        assert tool_obj.name in EXPECTED_TOOLS
        assert tool_obj.description.strip()
